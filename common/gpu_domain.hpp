#pragma once

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef LBM_MPI
#include <cuda_runtime.h>
#include <mpi.h>

namespace lbm_mpi {

inline void cuda_check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

class Session {
 public:
  Session(int& argc, char**& argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
  }
  ~Session() { MPI_Finalize(); }
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
};

inline int select_device() {
  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
  int local_rank, local_size, devices;
  MPI_Comm_rank(local, &local_rank);
  MPI_Comm_size(local, &local_size);
  cuda_check(cudaGetDeviceCount(&devices));
  if (devices == 0 || (devices != 1 && devices < local_size))
    throw std::runtime_error("Need one GPU per local MPI rank");
  const int device = devices == 1 ? 0 : local_rank;
  cudaDeviceProp properties{};
  cuda_check(cudaGetDeviceProperties(&properties, device));
  std::vector<cudaUUID_t> assigned(local_size);
  MPI_Allgather(&properties.uuid, sizeof(cudaUUID_t), MPI_BYTE,
                assigned.data(), sizeof(cudaUUID_t), MPI_BYTE, local);
  MPI_Comm_free(&local);
  for (int other=0; other<local_size; ++other) {
    if (other != local_rank &&
        std::equal(std::begin(properties.uuid.bytes), std::end(properties.uuid.bytes),
                   std::begin(assigned[other].bytes)))
      throw std::runtime_error("Multiple local MPI ranks selected the same GPU");
  }
  cuda_check(cudaSetDevice(device));
  return device;
}

} // namespace lbm_mpi
#endif

namespace lbm_gpu {

// An owned Z interval plus one ghost plane at each MPI interface. At the
// physical inlet and outlet the local allocation ends at the physical face.
class Domain {
 public:
  Domain(int nx, int ny, int nz) : plane_(static_cast<std::size_t>(nx)*ny), nz_(nz) {
#ifdef LBM_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    if (nz / size_ < 2) throw std::invalid_argument("MPI requires at least two Z planes per rank");
    if (plane_ > std::numeric_limits<int>::max() / 19)
      throw std::invalid_argument("MPI halo exceeds the message count limit");
    if (size_ > 1) {
      send_.resize(19*plane_);
      receive_.resize(19*plane_);
    }
#endif
    begin_ = start(rank_);
    end_ = start(rank_+1);
  }

  bool root() const { return rank_ == 0; }
  bool inlet() const { return rank_ == 0; }
  bool outlet() const { return rank_ == size_-1; }
  int origin() const { return begin_ - !inlet(); }
  int depth() const { return end_ + !outlet() - origin(); }
  std::size_t owned_begin() const { return inlet() ? 0 : plane_; }
  std::size_t owned_end() const { return owned_begin()+(end_-begin_)*plane_; }

  // Pack the direction-major plane through a pitched copy. MPI uses ordinary
  // host buffers so the same binaries work with MPI builds without CUDA support.
  void exchange(double* populations, std::size_t stride) const {
#ifdef LBM_MPI
    if (size_ == 1) return;
    const int lower = inlet() ? MPI_PROC_NULL : rank_-1;
    const int upper = outlet() ? MPI_PROC_NULL : rank_+1;
    transfer(populations, stride, owned_begin(), owned_end(), lower, upper, 0);
    transfer(populations, stride, owned_end()-plane_, 0, upper, lower, 1);
#else
    (void)populations;
    (void)stride;
#endif
  }

  void sum_step(double& fx, double& fy, double& fz, int& invalid) const {
#ifdef LBM_MPI
    if (size_ > 1) {
      double values[]{fx,fy,fz,static_cast<double>(invalid)};
      MPI_Allreduce(MPI_IN_PLACE, values, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      fx=values[0]; fy=values[1]; fz=values[2]; invalid=values[3]!=0;
    }
#else
    (void)fx; (void)fy; (void)fz; (void)invalid;
#endif
  }

  bool any_solid(bool present) const {
#ifdef LBM_MPI
    int found=present;
    MPI_Allreduce(MPI_IN_PLACE, &found, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return found!=0;
#else
    return present;
#endif
  }

  double max_time(double value) const {
#ifdef LBM_MPI
    if (size_ > 1) MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    return value;
  }

  template<class T>
  void gather(std::vector<T>& values) const {
#ifdef LBM_MPI
    if (size_ == 1) return;
    if (plane_ > std::numeric_limits<int>::max()/sizeof(T)/nz_)
      throw std::runtime_error("MPI snapshot exceeds the gather count limit; use --every 0");
    std::vector<int> counts(size_), offsets(size_);
    for (int rank=0; rank<size_; ++rank) {
      counts[rank]=(start(rank+1)-start(rank))*plane_*sizeof(T);
      offsets[rank]=start(rank)*plane_*sizeof(T);
    }
    std::vector<T> global(root() ? nz_*plane_ : 0);
    MPI_Gatherv(values.data()+owned_begin(), counts[rank_], MPI_BYTE, global.data(),
                counts.data(), offsets.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
    values.swap(global);
#else
    (void)values;
#endif
  }

 private:
  int start(int rank) const {
    return rank*(nz_/size_)+std::min(rank,nz_%size_);
  }

#ifdef LBM_MPI
  void transfer(double* populations, std::size_t stride, std::size_t source, std::size_t dest,
                int to, int from, int tag) const {
    const auto width = plane_*sizeof(double);
    if (to != MPI_PROC_NULL)
      lbm_mpi::cuda_check(cudaMemcpy2D(send_.data(), width, populations+source,
                                     stride*sizeof(double), width, 19, cudaMemcpyDeviceToHost));
    MPI_Sendrecv(send_.data(), static_cast<int>(send_.size()), MPI_DOUBLE, to, tag,
                 receive_.data(), static_cast<int>(receive_.size()), MPI_DOUBLE, from, tag,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (from != MPI_PROC_NULL)
      lbm_mpi::cuda_check(cudaMemcpy2D(populations+dest, stride*sizeof(double), receive_.data(),
                                     width, width, 19, cudaMemcpyHostToDevice));
  }

  mutable std::vector<double> send_, receive_;
#endif
  std::size_t plane_;
  int nz_, begin_, end_, rank_=0, size_=1;
};

} // namespace lbm_gpu

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lbm_host {

// Rasterize a closed OBJ mesh into a host mask with X as the fastest axis.
class ObjGeometry {
 public:
  static ObjGeometry load(const std::string& path, int nx, int ny, int nz) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open OBJ file: " + path);

    std::vector<Point> vertices;
    std::vector<std::array<std::size_t,3>> faces;
    std::string line;
    std::size_t line_number=0;
    while (std::getline(input,line)) {
      ++line_number;
      std::istringstream row(line.substr(0,line.find('#')));
      std::string kind;
      row >> kind;
      if (kind=="v") {
        Point v;
        if (!(row >> v.x >> v.y >> v.z) ||
            !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
          throw std::runtime_error("Invalid OBJ vertex at line " + std::to_string(line_number));
        vertices.push_back(v);
      } else if (kind=="f") {
        std::vector<std::size_t> face;
        std::string token;
        while (row >> token) {
          const auto index=token.substr(0,token.find('/'));
          std::size_t consumed=0;
          long long value=0;
          try { value=std::stoll(index,&consumed); }
          catch (const std::logic_error&) { consumed=0; }
          const auto count=static_cast<long long>(vertices.size());
          if (!consumed || consumed!=index.size() || value==0 || value>count || value < -count)
            throw std::runtime_error("Invalid OBJ face index at line " + std::to_string(line_number));
          face.push_back(static_cast<std::size_t>(value<0 ? count+value : value-1));
        }
        if (face.size()<3)
          throw std::runtime_error("OBJ face has fewer than three vertices at line " + std::to_string(line_number));
        for (std::size_t i=2;i<face.size();++i) faces.push_back({face[0],face[i-1],face[i]});
      }
    }
    if (input.bad()) throw std::runtime_error("Error reading OBJ file: " + path);
    if (faces.empty()) throw std::runtime_error("OBJ mesh has no faces: " + path);

    // Check closure at the indexed edges and fit only vertices used by faces.
    std::map<std::pair<std::size_t,std::size_t>,int> edges;
    Point low=vertices[faces.front()[0]], high=low;
    for (const auto& face:faces) {
      for (int i=0;i<3;++i) {
        const auto a=face[i], b=face[(i+1)%3];
        if (a==b) throw std::runtime_error("OBJ mesh has a degenerate face: " + path);
        if (++edges[std::minmax(a,b)]>2)
          throw std::runtime_error("OBJ mesh has a non-manifold edge: " + path);
        const auto v=vertices[a];
        low={std::min(low.x,v.x),std::min(low.y,v.y),std::min(low.z,v.z)};
        high={std::max(high.x,v.x),std::max(high.y,v.y),std::max(high.z,v.z)};
      }
    }
    for (const auto& edge:edges)
      if (edge.second!=2) throw std::runtime_error("OBJ mesh must be closed: " + path);

    const Point span{high.x-low.x,high.y-low.y,high.z-low.z};
    if (!(span.x>0 && span.y>0 && span.z>0) ||
        !std::isfinite(span.x) || !std::isfinite(span.y) || !std::isfinite(span.z))
      throw std::runtime_error("OBJ mesh must have finite, nonzero extent on all axes: " + path);
    const double scale=0.6*std::min({(nx-1)/span.x,(ny-1)/span.y,(nz-1)/span.z});
    if (!(scale>0) || !std::isfinite(scale)) throw std::runtime_error("Cannot scale OBJ mesh: " + path);
    auto fit=[&](Point v) -> Point {
      return {(v.x-low.x)*scale+0.5*((nx-1)-span.x*scale),
              (v.y-low.y)*scale+0.5*((ny-1)-span.y*scale),
              (v.z-low.z)*scale+0.5*((nz-1)-span.z*scale)};
    };

    ObjGeometry result;
    result.radius_=0.5*std::max(span.x,span.y)*scale;
    for (const auto& face:faces) {
      Triangle triangle{fit(vertices[face[0]]),fit(vertices[face[1]]),fit(vertices[face[2]])};
      const double area=edge(triangle.a,triangle.b,triangle.c.y,triangle.c.z);
      if (area==0) continue; // An X-directed ray does not cross this face.
      if (area<0) std::swap(triangle.b,triangle.c);
      result.triangles_.push_back(triangle);
    }
    return result;
  }

  double radius() const { return radius_; }

  std::size_t voxelize(std::uint8_t* mask, int nx, int ny, int depth, int first_z=0) const {
    // MPI ranks bin only faces touching their local slab, including halo planes.
    std::vector<std::vector<const Triangle*>> slices(depth);
    for (const auto& t:triangles_) {
      const auto lo=std::min({t.a.z,t.b.z,t.c.z});
      const auto hi=std::max({t.a.z,t.b.z,t.c.z});
      const int begin=std::max(0,static_cast<int>(std::ceil(lo))-first_z);
      const int end=std::min(depth-1,static_cast<int>(std::floor(hi))-first_z);
      for (int z=begin;z<=end;++z) slices[z].push_back(&t);
    }
    std::vector<double> crossings;
    std::size_t count=0;
    for (int z=0;z<depth;++z) {
      const double global_z=static_cast<double>(first_z)+z;
      for (int y=0;y<ny;++y) {
        crossings.clear();
        for (const auto* t:slices[z]) {
          const double a=edge(t->b,t->c,y,global_z);
          const double b=edge(t->c,t->a,y,global_z);
          const double c=edge(t->a,t->b,y,global_z);
          if (inside_edge(t->b,t->c,a) && inside_edge(t->c,t->a,b) && inside_edge(t->a,t->b,c))
            crossings.push_back((a*t->a.x+b*t->b.x+c*t->c.x)/(a+b+c));
        }
        // Fill between pairs of crossings. Half-open edges count shared
        // projected edges once and cancel tangencies by parity.
        if (crossings.size()%2!=0)
          throw std::runtime_error("Cannot voxelize OBJ mesh: odd number of surface crossings");
        std::sort(crossings.begin(),crossings.end());
        auto* row=mask+(static_cast<std::size_t>(z)*ny+y)*nx;
        std::fill_n(row,nx,std::uint8_t{0});
        for (std::size_t i=0;i<crossings.size();i+=2) {
          const int begin=std::max(0,static_cast<int>(std::ceil(crossings[i])));
          const int end=std::min(nx,static_cast<int>(std::ceil(crossings[i+1])));
          if (begin<end) {
            std::fill(row+begin,row+end,std::uint8_t{1});
            count+=end-begin;
          }
        }
      }
    }
    return count;
  }

 private:
  struct Point { double x, y, z; };
  struct Triangle { Point a, b, c; };

  static double edge(Point a, Point b, double y, double z) {
    // Canonical endpoint order makes shared-edge evaluations exact negatives.
    if (a.z>b.z || (a.z==b.z && a.y>b.y))
      return -((a.y-b.y)*(z-b.z)-(a.z-b.z)*(y-b.y));
    return (b.y-a.y)*(z-a.z)-(b.z-a.z)*(y-a.y);
  }

  static bool inside_edge(Point a, Point b, double side) {
    return side>0 || (side==0 && (b.z>a.z || (b.z==a.z && b.y<a.y)));
  }

  std::vector<Triangle> triangles_;
  double radius_=0;
};

} // namespace lbm_host

#pragma once
// 3D DDA ray casting for voxel traversal.
// Reference: plan_env/src/raycast.cpp (RayCaster class, Amanatides & Woo 1987)
// Adapted for sparse voxel maps (no fixed boundaries).

#include <Eigen/Core>

namespace rl_env {
class VoxelMap;

class RayCaster {
public:
  RayCaster();

  // Set resolution and map origin offset.
  // Reference: raycast.cpp:323-327 RayCaster::setParams
  void setParams(double resolution, const Eigen::Vector3d& origin);

  // Initialize a ray from start to end in world coordinates.
  // Internally converts to voxel-scale coordinates.
  // Reference: raycast.cpp:329-372 RayCaster::input
  bool setInput(const Eigen::Vector3d& start, const Eigen::Vector3d& end);

  // Get the next voxel coordinate along the ray.
  // Returns false when the ray reaches the endpoint.
  // Reference: raycast.cpp:374-407 RayCaster::nextId
  bool nextId(Eigen::Vector3i& idx);

  // Get the next world position along the ray.
  // Reference: raycast.cpp:409-442 RayCaster::nextPos
  bool nextPos(Eigen::Vector3d& pos);

  // Convenience: cast a single ray and collect all visited voxel indices.
  void castRay(const Eigen::Vector3d& start, const Eigen::Vector3d& end,
               std::vector<Eigen::Vector3i>& visited);

  // Convenience: cast a ray and find first occupied voxel.
  // Returns (hit, distance). hit=true if an occupied voxel was found.
  std::pair<bool, double> castRayUntilHit(
      const Eigen::Vector3d& start, const Eigen::Vector3d& end,
      const class VoxelMap& voxel_map);

private:
  double resolution_;
  Eigen::Vector3d half_;     // 0.5, 0.5, 0.5
  Eigen::Vector3d offset_;   // half - origin / resolution

  // Internal DDA state (in voxel-scale coordinates)
  Eigen::Vector3d start_, end_;
  double x_, y_, z_;
  double endX_, endY_, endZ_;
  int stepX_, stepY_, stepZ_;
  double tMaxX_, tMaxY_, tMaxZ_;
  double tDeltaX_, tDeltaY_, tDeltaZ_;
  double maxDist_;
};

}  // namespace rl_env

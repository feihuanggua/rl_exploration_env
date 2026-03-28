// 3D DDA ray casting implementation.
// Reference: plan_env/src/raycast.cpp (Amanatides & Woo, 1987)

#include "rl_env/ray_caster.h"
#include "rl_env/voxel_map.h"
#include <cmath>

namespace rl_env {

// Sign function
static int signum(double x) {
  return x == 0.0 ? 0 : (x < 0.0 ? -1 : 1);
}

// Find smallest positive t such that s + t*ds is an integer
static double intbound(double s, double ds) {
  if (ds < 0.0) {
    return intbound(-s, -ds);
  }
  s = fmod(fmod(s, 1.0) + 1.0, 1.0);
  return (1.0 - s) / ds;
}

RayCaster::RayCaster()
  : resolution_(0.1),
    half_(0.5, 0.5, 0.5),
    offset_(0.0, 0.0, 0.0) {}

void RayCaster::setParams(double resolution, const Eigen::Vector3d& origin) {
  resolution_ = resolution;
  half_ = Eigen::Vector3d(0.5, 0.5, 0.5);
  offset_ = half_ - origin / resolution_;
}

bool RayCaster::setInput(const Eigen::Vector3d& start, const Eigen::Vector3d& end) {
  // Convert to voxel-scale coordinates (reference: raycast.cpp:329-372)
  start_ = start / resolution_;
  end_   = end   / resolution_;

  x_   = std::floor(start_.x());
  y_   = std::floor(start_.y());
  z_   = std::floor(start_.z());
  endX_ = std::floor(end_.x());
  endY_ = std::floor(end_.y());
  endZ_ = std::floor(end_.z());

  maxDist_ = (end_ - start_).squaredNorm();

  double dx = endX_ - x_;
  double dy = endY_ - y_;
  double dz = endZ_ - z_;

  stepX_ = signum(dx);
  stepY_ = signum(dy);
  stepZ_ = signum(dz);

  tMaxX_ = intbound(start_.x(), dx);
  tMaxY_ = intbound(start_.y(), dy);
  tMaxZ_ = intbound(start_.z(), dz);

  tDeltaX_ = (stepX_ != 0) ? (double)stepX_ / dx : 1e30;
  tDeltaY_ = (stepY_ != 0) ? (double)stepY_ / dy : 1e30;
  tDeltaZ_ = (stepZ_ != 0) ? (double)stepZ_ / dz : 1e30;

  if (stepX_ == 0 && stepY_ == 0 && stepZ_ == 0)
    return false;
  return true;
}

bool RayCaster::nextId(Eigen::Vector3i& idx) {
  // Reference: raycast.cpp:374-407
  Eigen::Vector3d tmp(x_, y_, z_);
  idx = (tmp + offset_).cast<int>();

  if (x_ == endX_ && y_ == endY_ && z_ == endZ_) {
    return false;
  }

  if (tMaxX_ < tMaxY_) {
    if (tMaxX_ < tMaxZ_) {
      x_ += stepX_;
      tMaxX_ += tDeltaX_;
    } else {
      z_ += stepZ_;
      tMaxZ_ += tDeltaZ_;
    }
  } else {
    if (tMaxY_ < tMaxZ_) {
      y_ += stepY_;
      tMaxY_ += tDeltaY_;
    } else {
      z_ += stepZ_;
      tMaxZ_ += tDeltaZ_;
    }
  }

  return true;
}

bool RayCaster::nextPos(Eigen::Vector3d& pos) {
  // Reference: raycast.cpp:409-442
  Eigen::Vector3d tmp(x_, y_, z_);
  pos = (tmp + half_) * resolution_;

  if (x_ == endX_ && y_ == endY_ && z_ == endZ_) {
    return false;
  }

  if (tMaxX_ < tMaxY_) {
    if (tMaxX_ < tMaxZ_) {
      x_ += stepX_;
      tMaxX_ += tDeltaX_;
    } else {
      z_ += stepZ_;
      tMaxZ_ += tDeltaZ_;
    }
  } else {
    if (tMaxY_ < tMaxZ_) {
      y_ += stepY_;
      tMaxY_ += tDeltaY_;
    } else {
      z_ += stepZ_;
      tMaxZ_ += tDeltaZ_;
    }
  }

  return true;
}

void RayCaster::castRay(const Eigen::Vector3d& start, const Eigen::Vector3d& end,
                        std::vector<Eigen::Vector3i>& visited) {
  visited.clear();
  if (!setInput(start, end)) return;

  Eigen::Vector3i idx;
  while (nextId(idx)) {
    visited.push_back(idx);
  }
}

std::pair<bool, double> RayCaster::castRayUntilHit(
    const Eigen::Vector3d& start, const Eigen::Vector3d& end,
    const VoxelMap& voxel_map) {
  if (!setInput(start, end)) return {false, 0.0};

  double max_dist = (end - start).norm();
  Eigen::Vector3i idx;
  Eigen::Vector3d pos;

  while (nextId(idx)) {
    double dist = (Eigen::Vector3d(x_, y_, z_) - start_).norm() * resolution_;
    if (dist > max_dist) break;

    if (voxel_map.isOccupied(voxel_map.indexToPos(idx))) {
      return {true, dist};
    }
  }

  return {false, max_dist};
}

}  // namespace rl_env

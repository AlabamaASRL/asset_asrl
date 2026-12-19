#pragma once

#include <array>
#include <memory>
#include <string>

namespace ASSET {

void BuildSolarRadiationPressure(FunctionRegistry& reg, py::module& m);

class SolarRadiationPressureModel {
 public:
  SolarRadiationPressureModel(double area_mass, double coefficient,
                              double pressure_1au, double astronomical_unit);

  std::array<double, 3> acceleration(
      const std::array<double, 3>& position) const;

  template <class Scalar>
  std::array<Scalar, 3> acceleration_scalar(
      const std::array<Scalar, 3>& position) const {
    using std::sqrt;
    const Scalar x = position[0];
    const Scalar y = position[1];
    const Scalar z = position[2];
    const Scalar radius = sqrt(x * x + y * y + z * z);
    const Scalar scale = Scalar(scale_);
    return {scale * x / (radius * radius * radius),
            scale * y / (radius * radius * radius),
            scale * z / (radius * radius * radius)};
  }

  double area_mass() const { return area_mass_; }
  double coefficient() const { return coefficient_; }
  double pressure_1au() const { return pressure_1au_; }
  double astronomical_unit() const { return astronomical_unit_; }

 private:
  double area_mass_;
  double coefficient_;
  double pressure_1au_;
  double astronomical_unit_;
  double scale_;
};

}  // namespace ASSET

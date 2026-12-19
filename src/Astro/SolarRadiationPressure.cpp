#include "SolarRadiationPressure.h"

#include <cmath>
#include <stdexcept>

#include "VectorFunctions/VectorFunction.h"

namespace ASSET {

SolarRadiationPressureModel::SolarRadiationPressureModel(
    double area_mass, double coefficient, double pressure_1au,
    double astronomical_unit)
    : area_mass_(area_mass),
      coefficient_(coefficient),
      pressure_1au_(pressure_1au),
      astronomical_unit_(astronomical_unit),
      scale_(pressure_1au * coefficient * area_mass *
             astronomical_unit * astronomical_unit) {
  if (!std::isfinite(area_mass) || area_mass < 0.0 ||
      !std::isfinite(coefficient) || coefficient < 0.0 ||
      !std::isfinite(pressure_1au) || pressure_1au <= 0.0 ||
      !std::isfinite(astronomical_unit) || astronomical_unit <= 0.0) {
    throw std::invalid_argument(
        "SolarRadiationPressure parameters must be finite; area/mass and "
        "coefficient must be non-negative and pressure and AU must be positive");
  }
}

std::array<double, 3> SolarRadiationPressureModel::acceleration(
    const std::array<double, 3>& position) const {
  const double radius = std::sqrt(position[0] * position[0] +
                                   position[1] * position[1] +
                                   position[2] * position[2]);
  if (!std::isfinite(radius) || radius == 0.0) {
    throw std::invalid_argument(
        "SolarRadiationPressure position must have a finite, nonzero radius");
  }
  const double inv_radius_cubed = 1.0 / (radius * radius * radius);
  return {scale_ * position[0] * inv_radius_cubed,
          scale_ * position[1] * inv_radius_cubed,
          scale_ * position[2] * inv_radius_cubed};
}

struct SolarRadiationPressure
    : VectorFunction<SolarRadiationPressure, 3, 3, AutodiffFwd, AutodiffFwd> {
  using Base = VectorFunction<SolarRadiationPressure, 3, 3,
                             AutodiffFwd, AutodiffFwd>;
  DENSE_FUNCTION_BASE_TYPES(Base)
  static constexpr bool IsVectorizable = false;

  std::shared_ptr<const SolarRadiationPressureModel> model;

  SolarRadiationPressure(double area_mass, double coefficient,
                         double pressure_1au, double astronomical_unit)
      : model(std::make_shared<const SolarRadiationPressureModel>(
            area_mass, coefficient, pressure_1au, astronomical_unit)) {}

  template <class InType, class OutType>
  void compute_impl(ConstVectorBaseRef<InType> x,
                    ConstVectorBaseRef<OutType> fx_) const {
    using Scalar = typename InType::Scalar;
    const auto result = model->acceleration_scalar<Scalar>(
        {x[0], x[1], x[2]});
    auto& fx = fx_.const_cast_derived();
    for (int i = 0; i < 3; ++i) {
      fx[i] = result[i];
    }
  }

  static void Build(py::module& m, const char* name) {
    auto obj = py::class_<SolarRadiationPressure>(
        m, name, "Differentiable cannonball solar radiation pressure.");
    obj.def(py::init<double, double, double, double>(),
            py::arg("area_mass"), py::arg("coefficient") = 1.0,
            py::arg("pressure_1au") = 4.56e-6,
            py::arg("astronomical_unit") = 149597870700.0);
    obj.def_property_readonly(
        "area_mass", [](const SolarRadiationPressure& f) {
          return f.model->area_mass();
        });
    obj.def_property_readonly(
        "coefficient", [](const SolarRadiationPressure& f) {
          return f.model->coefficient();
        });
    obj.def_property_readonly(
        "pressure_1au", [](const SolarRadiationPressure& f) {
          return f.model->pressure_1au();
        });
    obj.def_property_readonly(
        "astronomical_unit", [](const SolarRadiationPressure& f) {
          return f.model->astronomical_unit();
        });
    obj.def("acceleration", [](const SolarRadiationPressure& f,
                              const Eigen::Vector3d& r) {
      const auto a = f.model->acceleration({r[0], r[1], r[2]});
      return Eigen::Vector3d(a[0], a[1], a[2]);
    }, py::arg("position"));
    Base::DenseBaseBuild(obj);
    obj.def("__call__",
            [](const SolarRadiationPressure& f,
               const GenericFunction<-1, -1>& position) {
              return GenericFunction<-1, -1>(f.eval(position));
            },
            py::arg("position"));
  }
};

void BuildSolarRadiationPressure(FunctionRegistry& reg, py::module& m) {
  reg.Build_Register<SolarRadiationPressure>(m, "SolarRadiationPressure");
}

}  // namespace ASSET

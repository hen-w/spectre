// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Identity.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/TimeDependent/CubicScale.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ProductMaps.hpp"
#include "Domain/CoordinateMaps/TimeDependent/ProductMaps.tpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Rotation.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotationMatrixHelpers.hpp"
#include "Domain/CoordinateMaps/TimeDependent/Translation.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/Domain/CoordinateMaps/TestMapHelpers.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Serialization/Serialize.hpp"

template <size_t Dim>
void test_RotScaleTrans() {
  MAKE_GENERATOR(gen);
  // define vars for FunctionOfTime::PiecewisePolynomial f(t) = t**2.
  double initial_t = -1.0;
  double t = -0.9;
  const double dt = 0.3;
  const double final_time = 2.0;
  constexpr size_t deriv_order = 3;
  const double inner_radius = 1.0;
  const double outer_radius = 50.0;
  const double angle = 1.0;
  const double omega = -2.0;
  const double dtomega = 2.0;
  const double d2tomega = 0.0;

  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<deriv_order>;
  using FoftPtr = std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>;
  using QuatFoT =
      domain::FunctionsOfTime::QuaternionFunctionOfTime<deriv_order>;
  using BlockRegion =
      typename domain::CoordinateMaps::TimeDependent::RotScaleTrans<
          Dim>::BlockRegion;
  std::unordered_map<std::string, FoftPtr> f_of_t_list{};
  std::array<DataVector, deriv_order + 1> init_func{};
  const std::array<DataVector, deriv_order + 1> init_func_trans{
      {{Dim, 1.0}, {Dim, -2.0}, {Dim, 2.0}, {Dim, 0.0}}};
  const std::array<DataVector, deriv_order + 1> init_func_a{
      {{0.58}, {0.0}, {0.0}, {0.0}}};
  const std::array<DataVector, deriv_order + 1> init_func_b{
      {{0.96}, {0.0}, {0.0}, {0.0}}};
  const std::string rot_f_of_t_name{"rotation_angle"};
  // custom_approx will be redifined multiple times below.
  Approx custom_approx = Approx::custom().epsilon(1.0).scale(1.0);

  if constexpr (Dim == 2) {
    init_func = {{{angle}, {omega}, {dtomega}, {d2tomega}}};
    f_of_t_list[rot_f_of_t_name] =
        std::make_unique<Polynomial>(initial_t, init_func, final_time + dt);
    custom_approx = Approx::custom().epsilon(5.0e-13).scale(1.0);
  } else {
    // Axis of rotation nhat = (1.0, -1.0, 1.0) / sqrt(3.0)
    DataVector axis{{1.0, -1.0, 1.0}};
    axis /= sqrt(3.0);
    init_func = {axis * angle, axis * omega, axis * dtomega, axis * d2tomega};
    // initial quaternion is (cos(angle/2), nhat*sin(angle/2))
    const std::array<DataVector, 1> init_quat{
        DataVector{{cos(angle / 2.0), axis[0] * sin(angle / 2.0),
                    axis[1] * sin(angle / 2.0), axis[2] * sin(angle / 2.0)}}};
    f_of_t_list[rot_f_of_t_name] = std::make_unique<QuatFoT>(
        initial_t, init_quat, init_func, final_time + dt);
    custom_approx = Approx::custom().epsilon(5.0e-11).scale(1.0);
  }
  f_of_t_list["expansion_a"] =
      std::make_unique<Polynomial>(initial_t, init_func_a, final_time);
  f_of_t_list["expansion_b"] =
      std::make_unique<Polynomial>(initial_t, init_func_b, final_time);
  f_of_t_list["translation"] =
      std::make_unique<Polynomial>(initial_t, init_func_trans, final_time + dt);

  const FoftPtr& scale_a_of_t = f_of_t_list.at("expansion_a");
  const FoftPtr& scale_b_of_t = f_of_t_list.at("expansion_b");
  const std::pair<std::string, std::string> scale_pair{"expansion_a",
                                                       "expansion_b"};

  const auto map_serialize_and_deserialize =
      [&](const auto scaling, const auto rotation, const auto translation,
          const auto region) {
        domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim> map{
            scaling, rotation, translation, inner_radius, outer_radius, region};
        return serialize_and_deserialize(map);
      };
  // Rotation, Scaling, Translation Inner
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_scale_trans_map_inner = map_serialize_and_deserialize(
          scale_pair, "rotation_angle", "translation", BlockRegion::Inner);

  // Rotation, Scaling, Translation Transition
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_scale_trans_map_transition = map_serialize_and_deserialize(
          scale_pair, "rotation_angle", "translation", BlockRegion::Transition);

  // Rotation, Scaling, Translation Outer
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_scale_trans_map_outer = map_serialize_and_deserialize(
          scale_pair, "rotation_angle", "translation", BlockRegion::Outer);

  // Rotation, Scaling Inner
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_scale_map_inner = map_serialize_and_deserialize(
          scale_pair, "rotation_angle", std::nullopt, BlockRegion::Inner);

  // Rotation, Scaling Transition
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_scale_map_transition = map_serialize_and_deserialize(
          scale_pair, "rotation_angle", std::nullopt, BlockRegion::Transition);

  // Rotation, Scaling Outer
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_scale_map_outer = map_serialize_and_deserialize(
          scale_pair, "rotation_angle", std::nullopt, BlockRegion::Outer);

  // Rotation, Translation Inner
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_trans_map_inner = map_serialize_and_deserialize(
          std::nullopt, "rotation_angle", "translation", BlockRegion::Inner);

  // Rotation, Translation Transition
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_trans_map_transition =
          map_serialize_and_deserialize(std::nullopt, "rotation_angle",
                                        "translation", BlockRegion::Transition);

  // Rotation, Translation Outer
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      rot_trans_map_outer = map_serialize_and_deserialize(
          std::nullopt, "rotation_angle", "translation", BlockRegion::Outer);

  // Scaling, Translation Inner
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      scale_trans_map_inner = map_serialize_and_deserialize(
          scale_pair, std::nullopt, "translation", BlockRegion::Inner);

  // Scaling, Translation Transition
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      scale_trans_map_transition = map_serialize_and_deserialize(
          scale_pair, std::nullopt, "translation", BlockRegion::Transition);

  // Scaling, Translation Outer
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      scale_trans_map_outer = map_serialize_and_deserialize(
          scale_pair, std::nullopt, "translation", BlockRegion::Outer);

  // Rotation (doesn't matter which region you use)
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim> rot_map =
      map_serialize_and_deserialize(std::nullopt, "rotation_angle",
                                    std::nullopt, BlockRegion::Inner);

  // Scaling Inner
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim> scale_map_inner =
      map_serialize_and_deserialize(scale_pair, std::nullopt, std::nullopt,
                                    BlockRegion::Inner);

  // Scaling Transition
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      scale_map_transition = map_serialize_and_deserialize(
          scale_pair, std::nullopt, std::nullopt, BlockRegion::Transition);

  // Scaling Outer
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim> scale_map_outer =
      map_serialize_and_deserialize(scale_pair, std::nullopt, std::nullopt,
                                    BlockRegion::Outer);

  // Translation Inner
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim> trans_map_inner =
      map_serialize_and_deserialize(std::nullopt, std::nullopt, "translation",
                                    BlockRegion::Inner);

  // Translation Transition
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>
      trans_map_transition = map_serialize_and_deserialize(
          std::nullopt, std::nullopt, "translation", BlockRegion::Transition);

  // Translation Outer
  domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim> trans_map_outer =
      map_serialize_and_deserialize(std::nullopt, std::nullopt, "translation",
                                    BlockRegion::Outer);

  const double far_double_1 = Dim == 2 ? 30.0 : 25.0;
  const double far_double_2 = Dim == 2 ? 35.36 : 28.87;
  UniformCustomDistribution<double> dist_double{-10.0, 10.0};
  UniformCustomDistribution<double> far_dist_double{far_double_1, far_double_2};
  std::array<double, Dim> point_xi{};
  std::array<DataVector, Dim> point_xi_dv{};
  std::array<double, Dim> far_point_xi{};
  fill_with_random_values(make_not_null(&point_xi), make_not_null(&gen),
                          make_not_null(&dist_double));
  fill_with_random_values(make_not_null(&far_point_xi), make_not_null(&gen),
                          make_not_null(&far_dist_double));
  for (size_t i = 0; i < Dim; i++) {
    auto points = make_with_random_values<DataVector>(
        make_not_null(&gen), make_not_null(&dist_double), DataVector(5));
    gsl::at(point_xi_dv, i) = points;
  }

  while (t < final_time) {
    std::array<double, Dim> translation{};
    std::array<double, Dim> expected_rotation{};
    std::array<DataVector, Dim> expected_rotation_dv{};
    std::array<double, Dim> far_expected_rotation{};
    const double radius = magnitude(point_xi);
    const DataVector radius_dv = magnitude(point_xi_dv);
    const double far_radius = magnitude(far_point_xi);
    const Matrix rot_matrix =
        rotation_matrix<Dim>(t, *(f_of_t_list[rot_f_of_t_name]));
    const Matrix deriv_rot_matrix =
        rotation_matrix_deriv<Dim>(t, *(f_of_t_list[rot_f_of_t_name]));
    const double scale_a = scale_a_of_t->func_and_deriv(t)[0][0];
    const double scale_b = scale_b_of_t->func_and_deriv(t)[0][0];
    double radial_scaling_factor = 0.0;
    double radial_translation_factor = 0.0;
    custom_approx = Approx::custom().epsilon(1e-9).scale(1.0);
    for (size_t i = 0; i < Dim; i++) {
      gsl::at(translation, i) = square(t);
      for (size_t j = 0; j < Dim; j++) {
        gsl::at(expected_rotation, i) +=
            rot_matrix(i, j) * gsl::at(point_xi, j);
        gsl::at(far_expected_rotation, i) +=
            rot_matrix(i, j) * gsl::at(far_point_xi, j);
      }
    }
    for (size_t i = 0; i < Dim; i++) {
      gsl::at(expected_rotation_dv, i) = rot_matrix(i, 0) * point_xi_dv[0];
      for (size_t j = 1; j < Dim; j++) {
        gsl::at(expected_rotation_dv, i) +=
            rot_matrix(i, j) * gsl::at(point_xi_dv, j);
      }
    }
    // Operator
    CHECK_ITERABLE_APPROX(trans_map_inner(point_xi, t, f_of_t_list),
                          point_xi + translation);
    CHECK_ITERABLE_APPROX(scale_map_inner(point_xi, t, f_of_t_list),
                          point_xi * scale_a);
    CHECK_ITERABLE_APPROX(rot_map(point_xi, t, f_of_t_list), expected_rotation);
    CHECK_ITERABLE_APPROX(rot_scale_map_inner(point_xi, t, f_of_t_list),
                          expected_rotation * scale_a);
    CHECK_ITERABLE_APPROX(rot_trans_map_inner(point_xi, t, f_of_t_list),
                          expected_rotation + translation);
    CHECK_ITERABLE_APPROX(scale_trans_map_inner(point_xi, t, f_of_t_list),
                          point_xi * scale_a + translation);
    CHECK_ITERABLE_APPROX(rot_scale_trans_map_inner(point_xi, t, f_of_t_list),
                          expected_rotation * scale_a + translation);
    // Operator DataVector
    CHECK_ITERABLE_APPROX(
        rot_scale_trans_map_inner(point_xi_dv, t, f_of_t_list),
        expected_rotation_dv * scale_a + translation);

    // Testing points close to inner radius
    radial_scaling_factor =
        ((inner_radius - radius) * (scale_a - scale_b) * outer_radius) /
        ((outer_radius - inner_radius) * radius);
    radial_translation_factor =
        (inner_radius - radius) / (outer_radius - inner_radius);
    CHECK_ITERABLE_APPROX(scale_map_transition(point_xi, t, f_of_t_list),
                          point_xi * (radial_scaling_factor + scale_a));
    CHECK_ITERABLE_APPROX(
        trans_map_transition(point_xi, t, f_of_t_list),
        point_xi + translation + translation * radial_translation_factor);
    CHECK_ITERABLE_APPROX(
        rot_scale_map_transition(point_xi, t, f_of_t_list),
        expected_rotation * (radial_scaling_factor + scale_a));
    CHECK_ITERABLE_APPROX(rot_trans_map_transition(point_xi, t, f_of_t_list),
                          expected_rotation + translation +
                              translation * radial_translation_factor);
    CHECK_ITERABLE_APPROX(scale_trans_map_transition(point_xi, t, f_of_t_list),
                          point_xi * (radial_scaling_factor + scale_a) +
                              translation +
                              translation * radial_translation_factor);
    CHECK_ITERABLE_APPROX(
        rot_scale_trans_map_transition(point_xi, t, f_of_t_list),
        expected_rotation * (radial_scaling_factor + scale_a) + translation +
            translation * radial_translation_factor);
    // Testing far points close to outer radius.
    if (far_radius < outer_radius) {
      radial_scaling_factor =
          ((outer_radius - far_radius) * (scale_a - scale_b) * inner_radius) /
          ((outer_radius - inner_radius) * far_radius);
      radial_translation_factor =
          (outer_radius - far_radius) / (outer_radius - inner_radius);
      CHECK_ITERABLE_APPROX(scale_map_transition(far_point_xi, t, f_of_t_list),
                            far_point_xi * (radial_scaling_factor + scale_b));
      CHECK_ITERABLE_APPROX(
          trans_map_transition(far_point_xi, t, f_of_t_list),
          far_point_xi + translation * radial_translation_factor);
      CHECK_ITERABLE_APPROX(
          rot_scale_map_transition(far_point_xi, t, f_of_t_list),
          far_expected_rotation * (radial_scaling_factor + scale_b));
      CHECK_ITERABLE_APPROX(
          rot_trans_map_transition(far_point_xi, t, f_of_t_list),
          far_expected_rotation + translation * radial_translation_factor);
      CHECK_ITERABLE_APPROX(
          scale_trans_map_transition(far_point_xi, t, f_of_t_list),
          far_point_xi * (radial_scaling_factor + scale_b) +
              translation * radial_translation_factor);
      CHECK_ITERABLE_APPROX(
          rot_scale_trans_map_transition(far_point_xi, t, f_of_t_list),
          far_expected_rotation * (radial_scaling_factor + scale_b) +
              translation * radial_translation_factor);
    } else {
      CHECK_ITERABLE_APPROX(scale_map_outer(far_point_xi, t, f_of_t_list),
                            far_point_xi * scale_b);
      CHECK_ITERABLE_APPROX(trans_map_outer(far_point_xi, t, f_of_t_list),
                            far_point_xi);
      CHECK_ITERABLE_APPROX(rot_scale_map_outer(far_point_xi, t, f_of_t_list),
                            far_expected_rotation * scale_b);
      CHECK_ITERABLE_APPROX(rot_trans_map_outer(far_point_xi, t, f_of_t_list),
                            far_expected_rotation);
      CHECK_ITERABLE_APPROX(scale_trans_map_outer(far_point_xi, t, f_of_t_list),
                            far_point_xi * scale_b);
      CHECK_ITERABLE_APPROX(
          rot_scale_trans_map_outer(far_point_xi, t, f_of_t_list),
          expected_rotation * scale_b);
    }

    const auto check_inner_maps_inverse = [&](const auto& point_to_check) {
      test_inverse_map(rot_map, point_to_check, t, f_of_t_list);
      test_inverse_map(scale_map_inner, point_to_check, t, f_of_t_list);
      test_inverse_map(trans_map_inner, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_scale_map_inner, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_trans_map_inner, point_to_check, t, f_of_t_list);
      test_inverse_map(scale_trans_map_inner, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_scale_trans_map_inner, point_to_check, t,
                       f_of_t_list);
    };
    const auto check_transition_maps_inverse = [&](const auto& point_to_check) {
      test_inverse_map(rot_map, point_to_check, t, f_of_t_list);
      test_inverse_map(scale_map_transition, point_to_check, t, f_of_t_list);
      test_inverse_map(trans_map_transition, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_scale_map_transition, point_to_check, t,
                       f_of_t_list);
      test_inverse_map(rot_trans_map_transition, point_to_check, t,
                       f_of_t_list);
      test_inverse_map(scale_trans_map_transition, point_to_check, t,
                       f_of_t_list);
      test_inverse_map(rot_scale_trans_map_transition, point_to_check, t,
                       f_of_t_list);
    };
    const auto check_outer_maps_inverse = [&](const auto& point_to_check) {
      test_inverse_map(rot_map, point_to_check, t, f_of_t_list);
      test_inverse_map(scale_map_outer, point_to_check, t, f_of_t_list);
      test_inverse_map(trans_map_outer, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_scale_map_outer, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_trans_map_outer, point_to_check, t, f_of_t_list);
      test_inverse_map(scale_trans_map_outer, point_to_check, t, f_of_t_list);
      test_inverse_map(rot_scale_trans_map_outer, point_to_check, t,
                       f_of_t_list);
    };
    const auto check_all_maps_frame_velocity = [&](const auto& point_to_check) {
      test_frame_velocity(rot_map, point_to_check, t, f_of_t_list,
                          custom_approx);
      test_frame_velocity(scale_map_inner, point_to_check, t, f_of_t_list);
      test_frame_velocity(trans_map_inner, point_to_check, t, f_of_t_list);
      test_frame_velocity(rot_scale_map_inner, point_to_check, t, f_of_t_list,
                          custom_approx);
      test_frame_velocity(rot_trans_map_inner, point_to_check, t, f_of_t_list,
                          custom_approx);
      test_frame_velocity(scale_trans_map_inner, point_to_check, t,
                          f_of_t_list);
      test_frame_velocity(rot_scale_trans_map_inner, point_to_check, t,
                          f_of_t_list, custom_approx);
      test_frame_velocity(scale_map_transition, point_to_check, t, f_of_t_list);
      test_frame_velocity(trans_map_transition, point_to_check, t, f_of_t_list);
      test_frame_velocity(rot_scale_map_transition, point_to_check, t,
                          f_of_t_list, custom_approx);
      test_frame_velocity(rot_trans_map_transition, point_to_check, t,
                          f_of_t_list, custom_approx);
      test_frame_velocity(scale_trans_map_transition, point_to_check, t,
                          f_of_t_list);
      test_frame_velocity(rot_scale_trans_map_transition, point_to_check, t,
                          f_of_t_list, custom_approx);
      test_frame_velocity(scale_map_outer, point_to_check, t, f_of_t_list);
      test_frame_velocity(trans_map_outer, point_to_check, t, f_of_t_list);
      test_frame_velocity(rot_scale_map_outer, point_to_check, t, f_of_t_list,
                          custom_approx);
      test_frame_velocity(rot_trans_map_outer, point_to_check, t, f_of_t_list,
                          custom_approx);
      test_frame_velocity(scale_trans_map_outer, point_to_check, t,
                          f_of_t_list);
      test_frame_velocity(rot_scale_trans_map_outer, point_to_check, t,
                          f_of_t_list, custom_approx);
    };
    const auto check_all_maps_jacobian = [&](const auto& point_to_check) {
      test_jacobian(rot_map, point_to_check, t, f_of_t_list, custom_approx);
      test_inv_jacobian(rot_map, point_to_check, t, f_of_t_list);
      test_jacobian(scale_map_inner, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(scale_map_inner, point_to_check, t, f_of_t_list);
      test_jacobian(scale_map_transition, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(scale_map_transition, point_to_check, t, f_of_t_list);
      test_jacobian(scale_map_outer, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(scale_map_outer, point_to_check, t, f_of_t_list);
      test_jacobian(trans_map_inner, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(trans_map_inner, point_to_check, t, f_of_t_list);
      test_jacobian(trans_map_transition, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(trans_map_transition, point_to_check, t, f_of_t_list);
      test_jacobian(trans_map_outer, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(trans_map_outer, point_to_check, t, f_of_t_list);
      test_jacobian(rot_scale_map_inner, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_scale_map_inner, point_to_check, t, f_of_t_list);
      test_jacobian(rot_scale_map_transition, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_scale_map_transition, point_to_check, t,
                        f_of_t_list);
      test_jacobian(rot_scale_map_outer, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_scale_map_outer, point_to_check, t, f_of_t_list);
      test_jacobian(rot_trans_map_inner, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_trans_map_inner, point_to_check, t, f_of_t_list);
      test_jacobian(rot_trans_map_transition, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_trans_map_transition, point_to_check, t,
                        f_of_t_list);
      test_jacobian(rot_trans_map_outer, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_trans_map_outer, point_to_check, t, f_of_t_list);
      test_jacobian(scale_trans_map_inner, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(scale_trans_map_inner, point_to_check, t, f_of_t_list);
      test_jacobian(scale_trans_map_transition, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(scale_trans_map_transition, point_to_check, t,
                        f_of_t_list);
      test_jacobian(scale_trans_map_outer, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(scale_trans_map_outer, point_to_check, t, f_of_t_list);
      test_jacobian(rot_scale_trans_map_inner, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_scale_trans_map_inner, point_to_check, t,
                        f_of_t_list);
      test_jacobian(rot_scale_trans_map_transition, point_to_check, t,
                    f_of_t_list, custom_approx);
      test_inv_jacobian(rot_scale_trans_map_transition, point_to_check, t,
                        f_of_t_list);
      test_jacobian(rot_scale_trans_map_outer, point_to_check, t, f_of_t_list,
                    custom_approx);
      test_inv_jacobian(rot_scale_trans_map_outer, point_to_check, t,
                        f_of_t_list);
    };

    if (radius <= inner_radius) {
      check_inner_maps_inverse(point_xi);
    } else {
      check_transition_maps_inverse(point_xi);
    }
    check_all_maps_frame_velocity(point_xi);
    check_all_maps_jacobian(point_xi);
    check_all_maps_jacobian(point_xi_dv);

    if (far_radius <= outer_radius) {
      check_transition_maps_inverse(far_point_xi);
    } else {
      check_outer_maps_inverse(far_point_xi);
    }
    check_all_maps_frame_velocity(far_point_xi);
    check_all_maps_jacobian(far_point_xi);

    t += dt;
  }

  // test serialized/deserialized map and names
  const auto rot_map_deserialized = serialize_and_deserialize(rot_map);
  const auto scale_map_inner_deserialized =
      serialize_and_deserialize(scale_map_inner);
  const auto scale_map_transition_deserialized =
      serialize_and_deserialize(scale_map_transition);
  const auto scale_map_outer_deserialized =
      serialize_and_deserialize(scale_map_outer);
  const auto trans_map_inner_deserialized =
      serialize_and_deserialize(trans_map_inner);
  const auto trans_map_transition_deserialized =
      serialize_and_deserialize(trans_map_transition);
  const auto trans_map_outer_deserialized =
      serialize_and_deserialize(trans_map_outer);
  const auto rot_scale_map_inner_deserialized =
      serialize_and_deserialize(rot_scale_map_inner);
  const auto rot_scale_map_transition_deserialized =
      serialize_and_deserialize(rot_scale_map_transition);
  const auto rot_scale_map_outer_deserialized =
      serialize_and_deserialize(rot_scale_map_outer);
  const auto rot_trans_map_inner_deserialized =
      serialize_and_deserialize(rot_trans_map_inner);
  const auto rot_trans_map_transition_deserialized =
      serialize_and_deserialize(rot_trans_map_transition);
  const auto rot_trans_map_outer_deserialized =
      serialize_and_deserialize(rot_trans_map_outer);
  const auto scale_trans_map_inner_deserialized =
      serialize_and_deserialize(scale_trans_map_inner);
  const auto scale_trans_map_transition_deserialized =
      serialize_and_deserialize(scale_trans_map_transition);
  const auto scale_trans_map_outer_deserialized =
      serialize_and_deserialize(scale_trans_map_outer);
  const auto rot_scale_trans_map_inner_deserialized =
      serialize_and_deserialize(rot_scale_trans_map_inner);
  const auto rot_scale_trans_map_transition_deserialized =
      serialize_and_deserialize(rot_scale_trans_map_transition);
  const auto rot_scale_trans_map_outer_deserialized =
      serialize_and_deserialize(rot_scale_trans_map_outer);

  CHECK(rot_map == rot_map_deserialized);
  CHECK(scale_map_inner == scale_map_inner_deserialized);
  CHECK(scale_map_transition == scale_map_transition_deserialized);
  CHECK(scale_map_outer == scale_map_outer_deserialized);
  CHECK(trans_map_inner == trans_map_inner_deserialized);
  CHECK(trans_map_transition == trans_map_transition_deserialized);
  CHECK(trans_map_outer == trans_map_outer_deserialized);
  CHECK(rot_scale_map_inner == rot_scale_map_inner_deserialized);
  CHECK(rot_scale_map_transition == rot_scale_map_transition_deserialized);
  CHECK(rot_scale_map_outer == rot_scale_map_outer_deserialized);
  CHECK(rot_trans_map_inner == rot_trans_map_inner_deserialized);
  CHECK(rot_trans_map_transition == rot_trans_map_transition_deserialized);
  CHECK(rot_trans_map_outer == rot_trans_map_outer_deserialized);
  CHECK(scale_trans_map_inner == scale_trans_map_inner_deserialized);
  CHECK(scale_trans_map_transition == scale_trans_map_transition_deserialized);
  CHECK(scale_trans_map_outer == scale_trans_map_outer_deserialized);
  CHECK(rot_scale_trans_map_inner == rot_scale_trans_map_inner_deserialized);
  CHECK(rot_scale_trans_map_transition ==
        rot_scale_trans_map_transition_deserialized);
  CHECK(rot_scale_trans_map_outer == rot_scale_trans_map_outer_deserialized);

  const auto check_names1 = [](const auto& names) {
    CHECK(names.size() == 1);
    CHECK((names.count("rotation_angle") == 1 or
           names.count("translation") == 1));
  };
  const auto check_names2 = [](const auto& names) {
    CHECK(names.size() == 2);
    CHECK((
        (names.count("rotation_angle") == 1 and
         names.count("translation") == 1) or
        (names.count("expansion_a") == 1 and names.count("expansion_b") == 1)));
  };
  const auto check_names3 = [](const auto& names) {
    CHECK(names.size() == 3);
    CHECK((
        (names.count("rotation_angle") == 1 and
         names.count("expansion_a") == 1 and names.count("expansion_b") == 1) or
        (names.count("translation") == 1 and names.count("expansion_a") == 1 and
         names.count("expansion_b") == 1)));
  };
  const auto check_names4 = [](const auto& names) {
    CHECK(names.size() == 4);
    CHECK((names.count("rotation_angle") == 1 and
           names.count("expansion_a") == 1 and
           names.count("expansion_b") == 1 and
           names.count("translation") == 1));
  };
  check_names1(rot_map.function_of_time_names());
  check_names1(trans_map_inner.function_of_time_names());
  check_names1(trans_map_transition.function_of_time_names());
  check_names1(trans_map_outer.function_of_time_names());
  check_names2(scale_map_inner.function_of_time_names());
  check_names2(scale_map_transition.function_of_time_names());
  check_names2(scale_map_outer.function_of_time_names());
  check_names2(rot_trans_map_inner.function_of_time_names());
  check_names2(rot_trans_map_transition.function_of_time_names());
  check_names2(rot_trans_map_outer.function_of_time_names());
  check_names3(rot_scale_map_inner.function_of_time_names());
  check_names3(rot_scale_map_transition.function_of_time_names());
  check_names3(rot_scale_map_outer.function_of_time_names());
  check_names3(scale_trans_map_inner.function_of_time_names());
  check_names3(scale_trans_map_transition.function_of_time_names());
  check_names3(scale_trans_map_outer.function_of_time_names());
  check_names4(rot_scale_trans_map_inner.function_of_time_names());
  check_names4(rot_scale_trans_map_transition.function_of_time_names());
  check_names4(rot_scale_trans_map_outer.function_of_time_names());
}
namespace {
// Functions of time with nonzero first and second derivatives: angular
// acceleration, unequal time-dependent scales below one (so that no point of
// the transition region is translated outside the outer radius) and an
// accelerating translation.
template <size_t Dim>
std::unordered_map<std::string,
                   std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
hessian_functions_of_time(const double initial_time) {
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<3>;
  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};
  const double expiration = initial_time + 10.0;
  if constexpr (Dim == 2) {
    functions_of_time["Rotation"] = std::make_unique<Polynomial>(
        initial_time, std::array<DataVector, 4>{{{0.7}, {-1.3}, {0.9}, {-0.6}}},
        expiration);
  } else {
    const std::array<DataVector, 1> initial_quaternion{
        DataVector{{cos(0.35), 0.6 * sin(0.35), 0.0, 0.8 * sin(0.35)}}};
    functions_of_time["Rotation"] =
        std::make_unique<domain::FunctionsOfTime::QuaternionFunctionOfTime<3>>(
            initial_time, initial_quaternion,
            std::array<DataVector, 4>{{{0.0, 0.0, 0.0},
                                       {0.4, -1.1, 0.7},
                                       {-0.5, 0.3, 0.8},
                                       {0.2, 0.6, -0.3}}},
            expiration);
  }
  functions_of_time["ExpansionA"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 4>{{{0.9}, {0.05}, {-0.1}, {0.2}}},
      expiration);
  functions_of_time["ExpansionB"] = std::make_unique<Polynomial>(
      initial_time, std::array<DataVector, 4>{{{0.95}, {-0.03}, {0.08}, {0.1}}},
      expiration);
  std::array<DataVector, 4> translation{};
  const std::array<std::array<double, 3>, 4> translation_values{
      {{{0.2, -0.1, 0.15}},
       {{0.3, 0.25, -0.2}},
       {{-0.4, 0.35, 0.1}},
       {{0.3, -0.2, 0.5}}}};
  for (size_t d = 0; d < 4; ++d) {
    gsl::at(translation, d) = DataVector{Dim};
    for (size_t i = 0; i < Dim; ++i) {
      gsl::at(translation, d)[i] = gsl::at(gsl::at(translation_values, d), i);
    }
  }
  functions_of_time["Translation"] =
      std::make_unique<Polynomial>(initial_time, translation, expiration);
  return functions_of_time;
}

// Points at distinct directions and the given radii.
template <size_t Dim>
std::array<DataVector, Dim> points_at_radii(const std::vector<double>& radii) {
  std::array<DataVector, Dim> points{};
  for (size_t i = 0; i < Dim; ++i) {
    gsl::at(points, i) = DataVector{radii.size()};
  }
  for (size_t p = 0; p < radii.size(); ++p) {
    const double angle = 0.4 + 1.3 * static_cast<double>(p);
    const double polar = 0.5 + 0.7 * static_cast<double>(p);
    if constexpr (Dim == 2) {
      points[0][p] = radii[p] * cos(angle);
      points[1][p] = radii[p] * sin(angle);
    } else {
      points[0][p] = radii[p] * sin(polar) * cos(angle);
      points[1][p] = radii[p] * sin(polar) * sin(angle);
      points[2][p] = radii[p] * cos(polar);
    }
  }
  return points;
}

template <size_t Dim>
void test_hessians() {
  CAPTURE(Dim);
  using Map = domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>;
  using BlockRegion = typename Map::BlockRegion;
  const double initial_time = 0.5;
  const double time = 0.8;
  const auto functions_of_time = hessian_functions_of_time<Dim>(initial_time);
  const double inner_radius = 2.0;
  const double outer_radius = 7.0;
  // The quaternion is integrated numerically, so its finite differences in
  // time are less accurate.
  Approx local_approx =
      Approx::custom().epsilon(Dim == 2 ? 1.0e-9 : 1.0e-8).scale(1.0);

  for (const bool with_expansion : {false, true}) {
    for (const bool with_rotation : {false, true}) {
      for (const bool with_translation : {false, true}) {
        if (not(with_expansion or with_rotation or with_translation)) {
          continue;
        }
        CAPTURE(with_expansion);
        CAPTURE(with_rotation);
        CAPTURE(with_translation);
        for (const auto region : {BlockRegion::Inner, BlockRegion::Transition,
                                  BlockRegion::Outer}) {
          CAPTURE(static_cast<int>(region));
          const Map map = serialize_and_deserialize(
              Map{with_expansion
                      ? std::optional<
                            std::pair<std::string, std::string>>{{"ExpansionA",
                                                                  "ExpansionB"}}
                      : std::nullopt,
                  with_rotation ? std::optional<std::string>{"Rotation"}
                                : std::nullopt,
                  with_translation ? std::optional<std::string>{"Translation"}
                                   : std::nullopt,
                  inner_radius, outer_radius, region});
          // The transition stencils extend to both sides of the region
          // radii, where the transition formulas still hold; points on both
          // sides of the midpoint where the evaluation formulas switch. The
          // affine regions include the origin.
          const auto points =
              region == BlockRegion::Transition
                  ? points_at_radii<Dim>(
                        {inner_radius, 2.7, 4.49, 4.51, 6.2, outer_radius})
                  : points_at_radii<Dim>({0.0, 0.3, 1.9, 5.0, 8.5});
          test_hessian_time_space(map, points, time, functions_of_time,
                                  local_approx);
          test_hessian_time_time(map, points, time, functions_of_time,
                                 local_approx);
          test_hessian_space_space(map, points, time, functions_of_time,
                                   local_approx);

          // The affine regions have no spatial Hessian; the time-space
          // Hessian of the inner region is independent of the translation.
          if (region != BlockRegion::Transition) {
            const auto spatial_hessian =
                map.hessian_space_space(points, time, functions_of_time);
            for (const auto& component : spatial_hessian) {
              CHECK(max(abs(component)) == 0.0);
            }
          }

          // The same Hessians through the generic CoordinateMap, and the
          // analytic inverse Hessian (the map does not support autodiff)
          // against the inverse of the forward Hessian computed
          // independently.
          const auto coordinate_map =
              domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
                  map);
          tnsr::I<DataVector, Dim, Frame::Grid> grid_points{};
          for (size_t i = 0; i < Dim; ++i) {
            grid_points.get(i) = gsl::at(points, i);
          }
          const auto direct_time_space =
              map.hessian_time_space(points, time, functions_of_time);
          const auto direct_time_time =
              map.hessian_time_time(points, time, functions_of_time);
          const auto direct_space_space =
              map.hessian_space_space(points, time, functions_of_time);
          const auto base_time_space = coordinate_map->hessian_time_space(
              grid_points, time, functions_of_time);
          const auto base_time_time = coordinate_map->hessian_time_time(
              grid_points, time, functions_of_time);
          const auto base_space_space = coordinate_map->hessian_space_space(
              grid_points, time, functions_of_time);
          const auto inverse_jacobian = coordinate_map->inv_jacobian(
              grid_points, time, functions_of_time);
          const auto inverse_hessian = coordinate_map->inv_hessian(
              grid_points, inverse_jacobian, time, functions_of_time);
          for (size_t i = 0; i < Dim; ++i) {
            CHECK_ITERABLE_APPROX(base_time_time.get(i),
                                  gsl::at(direct_time_time, i));
            for (size_t j = 0; j < Dim; ++j) {
              CHECK_ITERABLE_APPROX(base_time_space.get(i, j),
                                    direct_time_space.get(i, j));
              for (size_t k = 0; k < Dim; ++k) {
                CHECK_ITERABLE_APPROX(base_space_space.get(i, j, k),
                                      direct_space_space.get(i, j, k));
                // d^2 xi^i / dx^j dx^k = -K^i_l S^l_mn K^m_j K^n_k
                DataVector expected_inverse_hessian{points[0].size(), 0.0};
                for (size_t l = 0; l < Dim; ++l) {
                  for (size_t m = 0; m < Dim; ++m) {
                    for (size_t n = 0; n < Dim; ++n) {
                      expected_inverse_hessian -=
                          inverse_jacobian.get(i, l) *
                          direct_space_space.get(l, m, n) *
                          inverse_jacobian.get(m, j) *
                          inverse_jacobian.get(n, k);
                    }
                  }
                }
                CHECK_ITERABLE_APPROX(inverse_hessian.get(i, j, k),
                                      expected_inverse_hessian);
              }
            }
          }
          // The inverse Hessian is the spatial derivative of the inverse
          // Jacobian, d_k (dxi^i/dx^j), at a single point.
          if (region == BlockRegion::Transition) {
            const std::array<double, Dim> source_point = [&points]() {
              std::array<double, Dim> result{};
              for (size_t i = 0; i < Dim; ++i) {
                gsl::at(result, i) = gsl::at(points, i)[1];
              }
              return result;
            }();
            const auto target_point =
                map(source_point, time, functions_of_time);
            const auto inverse_jacobian_at =
                [&map, &time, &functions_of_time](
                    const std::array<double, Dim>& inertial_point) {
                  const auto grid_point =
                      map.inverse(inertial_point, time, functions_of_time);
                  const auto inv_jac =
                      map.inv_jacobian(*grid_point, time, functions_of_time);
                  std::array<double, Dim * Dim> result{};
                  for (size_t i = 0; i < Dim; ++i) {
                    for (size_t j = 0; j < Dim; ++j) {
                      gsl::at(result, i * Dim + j) = inv_jac.get(i, j);
                    }
                  }
                  return result;
                };
            for (size_t k = 0; k < Dim; ++k) {
              const auto numerical = numerical_derivative(
                  inverse_jacobian_at, target_point, k, 1.0e-4);
              for (size_t i = 0; i < Dim; ++i) {
                for (size_t j = 0; j < Dim; ++j) {
                  CHECK(inverse_hessian.get(i, j, k)[1] ==
                        local_approx(gsl::at(numerical, i * Dim + j)));
                }
              }
            }
          }
        }
      }
    }
  }

  // Equal time-dependent scales give a spatially affine transition. Its
  // spatial Hessian vanishes and its mixed Hessian is the scale rate times I.
  {
    std::unordered_map<std::string,
                       std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
        equal_scales{};
    using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
    equal_scales["ExpansionA"] = std::make_unique<Polynomial>(
        initial_time, std::array<DataVector, 3>{{{0.9}, {0.2}, {0.3}}},
        initial_time + 10.0);
    equal_scales["ExpansionB"] = std::make_unique<Polynomial>(
        initial_time, std::array<DataVector, 3>{{{0.9}, {0.2}, {0.3}}},
        initial_time + 10.0);
    const Map map{
        std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
        std::nullopt,
        std::nullopt,
        inner_radius,
        outer_radius,
        BlockRegion::Transition};
    const auto points = points_at_radii<Dim>({2.5, 4.0, 6.5});
    for (const auto& component :
         map.hessian_space_space(points, time, equal_scales)) {
      CHECK_ITERABLE_APPROX(component, DataVector(points[0].size(), 0.0));
    }
    const auto time_space = map.hessian_time_space(points, time, equal_scales);
    const double dt_scale = 0.2 + 0.3 * (time - initial_time);
    for (size_t i = 0; i < Dim; ++i) {
      for (size_t j = 0; j < Dim; ++j) {
        CHECK_ITERABLE_APPROX(
            time_space.get(i, j),
            DataVector(points[0].size(), i == j ? dt_scale : 0.0));
      }
    }
  }
}

// The configuration accessors return the constructor arguments, also after
// serialization and through the maps of a CoordinateMap.
template <size_t Dim>
void test_configuration() {
  using RotScaleTrans =
      domain::CoordinateMaps::TimeDependent::RotScaleTrans<Dim>;
  using BlockRegion = typename RotScaleTrans::BlockRegion;
  const std::pair<std::string, std::string> scale_pair{"expansion_a",
                                                       "expansion_b"};
  for (const auto region :
       {BlockRegion::Inner, BlockRegion::Transition, BlockRegion::Outer}) {
    const RotScaleTrans full{scale_pair, "rotation", "translation",
                             1.0,        5.0,        region};
    for (const auto& map : {full, serialize_and_deserialize(full)}) {
      CHECK(map.scale_a_f_of_t_name() ==
            std::optional<std::string>{"expansion_a"});
      CHECK(map.scale_b_f_of_t_name() ==
            std::optional<std::string>{"expansion_b"});
      CHECK(map.rot_f_of_t_name() == std::optional<std::string>{"rotation"});
      CHECK(map.trans_f_of_t_name() ==
            std::optional<std::string>{"translation"});
      CHECK(map.region() == region);
    }
    const RotScaleTrans scale_only{scale_pair, std::nullopt, std::nullopt,
                                   1.0,        5.0,          region};
    CHECK(scale_only.scale_a_f_of_t_name() ==
          std::optional<std::string>{"expansion_a"});
    CHECK(scale_only.scale_b_f_of_t_name() ==
          std::optional<std::string>{"expansion_b"});
    CHECK_FALSE(scale_only.rot_f_of_t_name().has_value());
    CHECK_FALSE(scale_only.trans_f_of_t_name().has_value());
    const RotScaleTrans rotation_only{std::nullopt, "rotation", std::nullopt,
                                      1.0,          5.0,        region};
    CHECK_FALSE(rotation_only.scale_a_f_of_t_name().has_value());
    CHECK_FALSE(rotation_only.scale_b_f_of_t_name().has_value());
    CHECK(rotation_only.rot_f_of_t_name() ==
          std::optional<std::string>{"rotation"});
    CHECK(rotation_only.region() == region);
    const auto coordinate_map =
        domain::make_coordinate_map<Frame::Grid, Frame::Inertial>(full);
    CHECK(std::get<0>(coordinate_map.maps()) == full);
  }
}
}  // namespace

namespace domain {
// [[Timeout, 45]]
SPECTRE_TEST_CASE("Unit.Domain.CoordinateMaps.TimeDependent.RotScaleTrans",
                  "[Domain][Unit]") {
  test_RotScaleTrans<2>();
  test_RotScaleTrans<3>();
  test_configuration<2>();
  test_configuration<3>();
}

// [[Timeout, 30]]
SPECTRE_TEST_CASE(
    "Unit.Domain.CoordinateMaps.TimeDependent.RotScaleTrans.Hessians",
    "[Domain][Unit]") {
  test_hessians<2>();
  test_hessians<3>();
}
}  // namespace domain

// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "Domain/Block.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Equiangular.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/Tags/FunctionsOfTime.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Tags.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Tags/Coordinates.hpp"
#include "Evolution/DgSubcell/Tags/Jacobians.hpp"
#include "Evolution/DgSubcell/Tags/Mesh.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/DataBox/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Time.hpp"
#include "Utilities/CloneUniquePtrs.hpp"
#include "Utilities/Gsl.hpp"

namespace grmhd::GhValenciaDivClean {
namespace {

void test() {
  const ElementId<3> element_id{
      0, {SegmentId{3, 4}, SegmentId{3, 4}, SegmentId{3, 7}}};

  Block<3> block{
      domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          domain::CoordinateMaps::Identity<3>{}),
      0,
      {}};

  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};

  ElementMap<3, Frame::Grid> element_map{
      element_id, block.is_time_dependent()
                      ? block.moving_mesh_logical_to_grid_map().get_clone()
                      : block.stationary_map().get_to_grid_frame()};
  const double time = 0.0;
  const Mesh<3> subcell_mesh{2, Spectral::Basis::FiniteDifference,
                             Spectral::Quadrature::CellCentered};

  using compute_tags = tmpl::list<
      evolution::dg::subcell::Tags::LogicalCoordinatesCompute<3>,
      ::domain::Tags::MappedCoordinates<
          ::domain::Tags::ElementMap<3, Frame::Grid>,
          evolution::dg::subcell::Tags::Coordinates<3, Frame::ElementLogical>,
          evolution::dg::subcell::Tags::Coordinates>,
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>,
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToInertialCompute<
          ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                        Frame::Inertial>,
          3>,
      evolution::dg::subcell::fd::Tags::DetInverseJacobianLogicalToGridCompute<
          3>,
      evolution::dg::subcell::fd::Tags::
          DetInverseJacobianLogicalToInertialCompute<
              ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                            Frame::Inertial>,
              3>>;
#ifdef SPECTRE_AUTODIFF
  using hessian_compute_tags = tmpl::list<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>,
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertialCompute<
          ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                        Frame::Inertial>,
          3>>;
#else
  using hessian_compute_tags = tmpl::list<>;
#endif  // SPECTRE_AUTODIFF

  auto box = db::create<
      db::AddSimpleTags<evolution::dg::subcell::Tags::Mesh<3>,
                        domain::Tags::ElementMap<3, Frame::Grid>,
                        domain::CoordinateMaps::Tags::CoordinateMap<
                            3, Frame::Grid, Frame::Inertial>,
                        ::Tags::Time, domain::Tags::FunctionsOfTimeInitialize>,
      db::AddComputeTags<tmpl::append<compute_tags, hessian_compute_tags>>>(
      subcell_mesh, std::move(element_map),
      domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          domain::CoordinateMaps::Identity<3>{}),
      time, clone_unique_ptrs(functions_of_time));
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>>(
      "InverseJacobian(Logical,Grid)");
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>>(
      "InverseHessian(Logical,Grid)");
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::DetInverseJacobianLogicalToGridCompute<
          3>>("Det(InverseJacobian(Logical,Grid))");
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToInertialCompute<
          ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                        Frame::Inertial>,
          3>>("InverseJacobian(Logical,Inertial)");
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertialCompute<
          ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                        Frame::Inertial>,
          3>>("InverseHessian(Logical,Inertial)");
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::
          DetInverseJacobianLogicalToInertialCompute<
              ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                            Frame::Inertial>,
              3>>("Det(InverseJacobian(Logical,Inertial))");
#ifdef SPECTRE_AUTODIFF
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>>(
      "InverseHessian(Logical,Grid)");
  TestHelpers::db::test_compute_tag<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertialCompute<
          ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                        Frame::Inertial>,
          3>>("InverseHessian(Logical,Inertial)");
#endif  // SPECTRE_AUTODIFF

  const auto& inv_jac_grid = db::get<
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToGrid<3>>(box);
  const auto& inv_jac_inertial = db::get<
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToInertial<3>>(
      box);

  // Check that the two jacobians in frames connected by an identity map are
  // identical
  for (size_t storage_index = 0; storage_index < inv_jac_inertial.size();
       ++storage_index) {
    CHECK_ITERABLE_APPROX(inv_jac_inertial[storage_index],
                          inv_jac_grid[storage_index]);
  }

  const auto& inv_hes_grid =
      db::get<evolution::dg::subcell::fd::Tags::InverseHessianLogicalToGrid<3>>(
          box);
  const auto& inv_hes_inertial = db::get<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertial<3>>(
      box);

  // Check that the two hessians in frames connected by an identity map are
  // identical
  for (size_t storage_index = 0; storage_index < inv_hes_inertial.size();
       ++storage_index) {
    CHECK_ITERABLE_APPROX(inv_hes_inertial[storage_index],
                          inv_hes_grid[storage_index]);
  }

  const auto& det_inv_jac_grid = db::get<
      evolution::dg::subcell::fd::Tags::DetInverseJacobianLogicalToGrid>(box);
  const auto& det_inv_jac_inertial = db::get<
      evolution::dg::subcell::fd::Tags::DetInverseJacobianLogicalToInertial>(
      box);
  CHECK_ITERABLE_APPROX(get(det_inv_jac_inertial), get(det_inv_jac_grid));

#ifdef SPECTRE_AUTODIFF
  const auto& inv_hess_grid =
      db::get<evolution::dg::subcell::fd::Tags::InverseHessianLogicalToGrid<3>>(
          box);
  const auto& inv_hess_inertial = db::get<
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertial<3>>(
      box);

  // Check that the two hessians in frames connected by an identity map are
  // identical
  for (size_t storage_index = 0; storage_index < inv_hess_inertial.size();
       ++storage_index) {
    CHECK_ITERABLE_APPROX(inv_hess_inertial[storage_index],
                          inv_hess_grid[storage_index]);
  }
#endif  // SPECTRE_AUTODIFF
}

#ifdef SPECTRE_AUTODIFF
// A curved static logical-to-grid map (Equiangular in every direction, which
// supports autodiff) followed by a moving RotScaleTrans grid-to-inertial map
// (rigid and non-affine transition regions with rotation, unequal
// expansions and a translation taper), which does not support autodiff and
// so takes the analytic Hessian route. The logical-to-inertial inverse
// Hessian at the subcell points against finite differences, in the inertial
// coordinates, of the composite inverse Jacobian evaluated through the
// inverse maps; then a change of time without a change of the mesh extents.
void test_moving_inverse_hessian() {
  using Equiangular = domain::CoordinateMaps::Equiangular;
  using Equiangular3D =
      domain::CoordinateMaps::ProductOf3Maps<Equiangular, Equiangular,
                                             Equiangular>;
  using RotScaleTrans = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
  const ElementId<3> element_id{
      0, {SegmentId{1, 1}, SegmentId{1, 0}, SegmentId{2, 3}}};
  const auto block_map =
      domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          Equiangular3D{Equiangular{-1.0, 1.0, 2.0, 5.0},
                        Equiangular{-1.0, 1.0, -1.0, 1.5},
                        Equiangular{-1.0, 1.0, 0.5, 3.0}});
  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      functions_of_time{};
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
  functions_of_time["ExpansionA"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.0}, {0.2}, {-0.1}}}, 10.0);
  functions_of_time["ExpansionB"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.0}, {-0.05}, {0.02}}}, 10.0);
  functions_of_time["Rotation"] =
      std::make_unique<domain::FunctionsOfTime::QuaternionFunctionOfTime<2>>(
          0.0, std::array<DataVector, 1>{DataVector{{1.0, 0.0, 0.0, 0.0}}},
          std::array<DataVector, 3>{
              {{0.0, 0.0, 0.0}, {0.4, -0.3, 0.8}, {0.0, 0.0, 0.0}}},
          10.0);
  functions_of_time["Translation"] = std::make_unique<Polynomial>(
      0.0,
      std::array<DataVector, 3>{
          {{0.0, 0.0, 0.0}, {0.3, -0.2, 0.1}, {0.0, 0.0, 0.0}}},
      10.0);
  const Mesh<3> subcell_mesh{5, Spectral::Basis::FiniteDifference,
                             Spectral::Quadrature::CellCentered};
  using compute_tags = tmpl::list<
      evolution::dg::subcell::Tags::LogicalCoordinatesCompute<3>,
      ::domain::Tags::MappedCoordinates<
          ::domain::Tags::ElementMap<3, Frame::Grid>,
          evolution::dg::subcell::Tags::Coordinates<3, Frame::ElementLogical>,
          evolution::dg::subcell::Tags::Coordinates>,
      evolution::dg::subcell::fd::Tags::InverseJacobianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>,
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToGridCompute<
          ::domain::Tags::ElementMap<3, Frame::Grid>, 3>,
      evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertialCompute<
          ::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                        Frame::Inertial>,
          3>>;
  for (const auto region : {RotScaleTrans::BlockRegion::Inner,
                            RotScaleTrans::BlockRegion::Transition}) {
    CAPTURE(static_cast<int>(region));
    // The inverse of the map selects its formula by radius, so the rigid
    // region encloses the element and the transition region contains it.
    const bool rigid = region == RotScaleTrans::BlockRegion::Inner;
    const RotScaleTrans moving_map{
        std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
        "Rotation",
        "Translation",
        rigid ? 10.0 : 1.0,
        rigid ? 20.0 : 9.0,
        region};
    const auto grid_to_inertial =
        domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
            moving_map);
    REQUIRE_FALSE(grid_to_inertial->supports_hessian());
    const ElementMap<3, Frame::Grid> element_map{element_id,
                                                 block_map->get_clone()};
    auto box = db::create<
        db::AddSimpleTags<evolution::dg::subcell::Tags::Mesh<3>,
                          domain::Tags::ElementMap<3, Frame::Grid>,
                          domain::CoordinateMaps::Tags::CoordinateMap<
                              3, Frame::Grid, Frame::Inertial>,
                          ::Tags::Time, domain::Tags::FunctionsOfTime>,
        db::AddComputeTags<compute_tags>>(
        subcell_mesh,
        ElementMap<3, Frame::Grid>{element_id, block_map->get_clone()},
        grid_to_inertial->get_clone(), 0.7,
        clone_unique_ptrs(functions_of_time));
    for (const double time : {0.7, 1.9}) {
      CAPTURE(time);
      db::mutate<::Tags::Time>(
          [&time](const gsl::not_null<double*> box_time) { *box_time = time; },
          make_not_null(&box));
      const auto& inverse_hessian = db::get<
          evolution::dg::subcell::fd::Tags::InverseHessianLogicalToInertial<3>>(
          box);
      const auto& grid_coordinates =
          db::get<evolution::dg::subcell::Tags::Coordinates<3, Frame::Grid>>(
              box);
      // The logical-to-inertial inverse Jacobian at an inertial point.
      const auto inverse_jacobian_at =
          [&](const std::array<double, 3>& inertial_point) {
            const auto grid_point = *grid_to_inertial->inverse(
                tnsr::I<double, 3, Frame::Inertial>{inertial_point}, time,
                functions_of_time);
            const auto logical_point = element_map.inverse(grid_point);
            const auto logical_to_grid =
                element_map.inv_jacobian(logical_point);
            const auto grid_to_inertial_inv_jac =
                grid_to_inertial->inv_jacobian(grid_point, time,
                                               functions_of_time);
            std::array<double, 9> result{};
            for (size_t a = 0; a < 3; ++a) {
              for (size_t j = 0; j < 3; ++j) {
                for (size_t b = 0; b < 3; ++b) {
                  gsl::at(result, a + 3 * j) +=
                      logical_to_grid.get(a, b) *
                      grid_to_inertial_inv_jac.get(b, j);
                }
              }
            }
            return result;
          };
      for (const size_t point : {size_t{0}, size_t{62}, size_t{124}}) {
        CAPTURE(point);
        tnsr::I<double, 3, Frame::Grid> grid_point{};
        for (size_t i = 0; i < 3; ++i) {
          grid_point.get(i) = grid_coordinates.get(i)[point];
        }
        const auto inertial_point =
            (*grid_to_inertial)(grid_point, time, functions_of_time);
        for (size_t k = 0; k < 3; ++k) {
          const auto numerical = numerical_derivative(
              inverse_jacobian_at,
              std::array<double, 3>{{get<0>(inertial_point),
                                     get<1>(inertial_point),
                                     get<2>(inertial_point)}},
              k, 1.0e-4);
          for (size_t a = 0; a < 3; ++a) {
            for (size_t j = 0; j < 3; ++j) {
              CHECK(inverse_hessian.get(a, j, k)[point] ==
                    approx(gsl::at(numerical, a + 3 * j))
                        .epsilon(1.0e-7)
                        .scale(1.0));
            }
          }
        }
      }
    }
  }
}
#endif  // SPECTRE_AUTODIFF

SPECTRE_TEST_CASE("Unit.Evolution.DgSubcell.JacobianCompute",
                  "[Unit][Evolution]") {
  test();
#ifdef SPECTRE_AUTODIFF
  test_moving_inverse_hessian();
#endif  // SPECTRE_AUTODIFF
}
}  // namespace
}  // namespace grmhd::GhValenciaDivClean

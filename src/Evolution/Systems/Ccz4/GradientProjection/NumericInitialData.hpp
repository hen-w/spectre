// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <pup.h>
#include <string>
#include <variant>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/TagName.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "Evolution/NumericInitialData.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/System.hpp"
#include "IO/Importers/Actions/ReadVolumeData.hpp"
#include "IO/Importers/ObservationSelector.hpp"
#include "IO/Importers/Tags.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

namespace Ccz4::GradientProjection {
/*!
 * \brief Numeric initial data loaded from volume data files.
 *
 * \details The evolved physical fields (`System::physical_tags`) are read from
 * volume data files, such as those written by the `ObserveFields` event of an
 * evolution with this system, and set on the active grid of each element (see
 * `Actions::SetInitialData` and `Actions::ReceiveNumericInitialData`). The
 * stored gradients are not read: they are recomputed before every use. See
 * `importers::Actions::ReadAllVolumeDataAndDistribute` for how the data are
 * selected and, where needed, interpolated.
 */
class NumericInitialData : public evolution::initial_data::InitialData,
                           public evolution::NumericInitialData {
 public:
  template <typename Tag>
  struct VarName {
    using tag = Tag;
    static std::string name() { return db::tag_name<Tag>(); }
    using type = std::string;
    static constexpr Options::String help =
        "Name of the variable in the volume data file";
  };

  // The variables that are loaded from the volume data files
  using all_vars = System::physical_tags;

  struct Ccz4Vars : tuples::tagged_tuple_from_typelist<
                        db::wrap_tags_in<VarName, all_vars>> {
    static constexpr Options::String help =
        "The evolved CCZ4 fields: 'Conformal(SpatialMetric)', "
        "'ConformalFactor', 'ATilde', 'TraceExtrinsicCurvature', 'Theta', "
        "'GammaHat', 'Lapse', 'Shift' and 'AuxiliaryShiftB'.";
    using options = tags_list;
    using TaggedTuple::TaggedTuple;
  };

  // Input-file options
  struct Variables {
    using type = Ccz4Vars;
    static constexpr Options::String help =
        "Names of the evolved CCZ4 fields in the volume data file.";
  };

  using options =
      tmpl::push_back<importers::ImporterOptions::tags_list, Variables>;

  static constexpr Options::String help =
      "Numeric initial data loaded from volume data files: the evolved CCZ4 "
      "fields are set on the active grid of each element.";

  NumericInitialData() = default;
  NumericInitialData(const NumericInitialData& rhs) = default;
  NumericInitialData& operator=(const NumericInitialData& rhs) = default;
  NumericInitialData(NumericInitialData&& /*rhs*/) = default;
  NumericInitialData& operator=(NumericInitialData&& /*rhs*/) = default;
  ~NumericInitialData() override = default;

  /// \cond
  explicit NumericInitialData(CkMigrateMessage* msg);
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(NumericInitialData);
  /// \endcond

  std::unique_ptr<evolution::initial_data::InitialData> get_clone()
      const override {
    return std::make_unique<NumericInitialData>(*this);
  }

  NumericInitialData(
      std::string file_glob, std::string subfile_name,
      std::variant<double, importers::ObservationSelector> observation_value,
      std::optional<double> observation_value_epsilon,
      bool enable_interpolation, Ccz4Vars selected_variables);

  const importers::ImporterOptions& importer_options() const {
    return importer_options_;
  }

  const Ccz4Vars& selected_variables() const { return selected_variables_; }

  /// Identifies the data in the element inboxes; depends on the file glob and
  /// the subgroup only.
  size_t volume_data_id() const;

  /// Set the names of the datasets to read from the volume data files.
  template <typename... AllTags>
  void select_for_import(
      const gsl::not_null<tuples::TaggedTuple<AllTags...>*> fields) const {
    tmpl::for_each<all_vars>(
        [&fields, this]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          get<importers::Tags::Selected<Tag>>(*fields) =
              get<VarName<Tag>>(selected_variables_);
        });
  }

  void pup(PUP::er& p) override;

  friend bool operator==(const NumericInitialData& lhs,
                         const NumericInitialData& rhs);

 private:
  importers::ImporterOptions importer_options_{};
  Ccz4Vars selected_variables_{};
};
}  // namespace Ccz4::GradientProjection

# Distributed under the MIT License.
# See LICENSE.txt for details.

import unittest

from spectre.Domain.Creators import BinaryCompactObject, DomainCreator3D
from spectre.Domain.Creators.TimeDependentOptions import (
    BinaryCompactObjectTimeDependentOptions,
    RotationMapOptions,
)


class TestBinaryCompactObject(unittest.TestCase):
    def test_construction(self):
        binary_compact_object_no_time_dependence = BinaryCompactObject(
            inner_radius_a=0.5,
            outer_radius_a=2.0,
            x_coord_a=5.0,
            excise_a=True,
            use_logarithmic_map_a=True,
            inner_radius_b=0.5,
            outer_radius_b=2.0,
            x_coord_b=-5.0,
            excise_b=True,
            use_logarithmic_map_b=True,
            center_of_mass_offset=[0.1, 0.2],
            envelope_radius=50.0,
            outer_radius=600.0,
            cube_scale=1.2,
            initial_refinement=1,
            initial_number_of_grid_points=5,
            use_equiangular_map=True,
            radial_partitioning_outer_shell=[],
            opening_angle_in_degrees=120.0,
            time_dependent_options=None,
        )
        rotation_map = RotationMapOptions([[0.0, 0.0, 0.0, 1.0]], 100.0)
        bco_time_dependent_options = BinaryCompactObjectTimeDependentOptions(
            0.0,
            None,
            rotation_map,
            None,
            None,
            None,
            None,
            None,
        )
        binary_compact_object_time_dependence = BinaryCompactObject(
            inner_radius_a=0.5,
            outer_radius_a=2.0,
            x_coord_a=5.0,
            excise_a=True,
            use_logarithmic_map_a=True,
            inner_radius_b=0.5,
            outer_radius_b=2.0,
            x_coord_b=-5.0,
            excise_b=True,
            use_logarithmic_map_b=True,
            center_of_mass_offset=[0.1, 0.2],
            envelope_radius=50.0,
            outer_radius=600.0,
            cube_scale=1.2,
            initial_refinement=1,
            initial_number_of_grid_points=5,
            use_equiangular_map=True,
            radial_partitioning_outer_shell=[],
            opening_angle_in_degrees=120.0,
            time_dependent_options=bco_time_dependent_options,
        )
        self.assertIsInstance(
            binary_compact_object_no_time_dependence, DomainCreator3D
        )
        self.assertIsInstance(
            binary_compact_object_time_dependence, DomainCreator3D
        )
        self.assertNotEqual(
            binary_compact_object_time_dependence,
            binary_compact_object_no_time_dependence,
        )

    def test_wavezone_basis(self):
        arguments = [
            0.5,
            2.0,
            5.0,
            True,
            True,
            0.5,
            2.0,
            -5.0,
            True,
            True,
            [0.1, 0.2],
            50.0,
            600.0,
            1.2,
            0,
            6,
            True,
            [],
            120.0,
            None,
        ]
        # A positional call in the argument order that predates the option
        # keeps the wedge wavezone: 24 object blocks, 10 envelope and 10
        # outer-shell wedges.
        positional = BinaryCompactObject(*arguments)
        wedges = BinaryCompactObject(
            *arguments, spherical_harmonics_in_wavezone=False
        )
        self.assertEqual(len(positional.block_names()), 44)
        self.assertEqual(positional.block_names(), wedges.block_names())
        self.assertIn("OuterShell0UpperZLeft", wedges.block_names())
        # The spherical-harmonic wavezone is a single outer-shell block (the
        # creator requires L >= 6).
        harmonic = BinaryCompactObject(
            *arguments, spherical_harmonics_in_wavezone=True
        )
        self.assertEqual(len(harmonic.block_names()), 35)
        self.assertEqual(harmonic.block_names()[-1], "OuterShell0")
        self.assertEqual(harmonic.block_names()[:34], wedges.block_names()[:34])


if __name__ == "__main__":
    unittest.main(verbosity=2)

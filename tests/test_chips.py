import unittest
from unittest.mock import patch

from rsi import hardware_ascend
from rsi.plugins.hardware import chips


class ChipProfileTests(unittest.TestCase):
    def test_identify_known_families_from_observed_names(self):
        self.assertEqual(chips.identify("Ascend910B").family, "910B")
        self.assertEqual(chips.identify("Ascend910C").family, "910C")
        self.assertEqual(chips.identify("Ascend 950DT").family, "950")
        self.assertEqual(chips.identify(None, "950DT").family, "950")

    def test_identify_unknown_returns_none(self):
        self.assertIsNone(chips.identify("Ascend310P"))
        self.assertIsNone(chips.identify(None, None))

    def test_family_link_cost_tables_cover_generation_fabrics(self):
        self.assertEqual(chips.link_cost("HCCS", "910B"), 1)
        self.assertEqual(chips.link_cost("UB", "950"), 1)
        self.assertEqual(chips.link_cost("HCCS_SW", "950"), 2)
        # Family tables win over the generic union; unknown labels stay worst.
        self.assertNotIn("UB", chips.PROFILE_910B.link_cost)
        self.assertEqual(chips.link_cost("UB", "910B"), chips.GENERIC_LINK_COST["UB"])
        self.assertGreater(chips.link_cost("SOMETHING_NEW", "950"),
                           max(chips.PROFILE_950.link_cost.values()))
        self.assertGreater(chips.link_cost(None), max(chips.GENERIC_LINK_COST.values()))

    def test_priors_are_provenance_tagged_and_measured_capacity_wins(self):
        prior = chips.priors("950")
        self.assertEqual(prior["provenance"], "catalog-prior")
        self.assertEqual(prior["capacity_gib"], 144.0)
        self.assertIsNone(prior["compute_tflops"])
        self.assertTrue(any("catalog prior" in note or "no catalog" in note
                            for note in prior["assumptions"]))
        measured = chips.priors("910B", measured_capacity_gib=61.0)
        self.assertEqual(measured["capacity_gib"], 61.0)
        self.assertTrue(any("measured" in note for note in measured["assumptions"]))
        with self.assertRaises(ValueError):
            chips.priors("3090")

    def test_suggested_cap_scales_with_measured_capacity(self):
        self.assertEqual(chips.suggested_hbm_cap_gib(64), 54.4)
        self.assertEqual(chips.suggested_hbm_cap_gib(144), 122.4)
        with self.assertRaises(ValueError):
            chips.suggested_hbm_cap_gib(0)

    def test_discover_devices_attaches_chip_family(self):
        def smi(*args, **kwargs):
            if not args:
                return ""
            return {
                "-m": "0 0 0 19 Ascend910B\n1 0 1 32 Ascend 950DT",
                "topo": "    Phy-ID19 Phy-ID32\nPhy-ID19 X UB\nPhy-ID32 UB X",
                "board": "NPU Name : product-code\nPCIe Bus Info : 0000:8D:00.0\nFirmware Version : 1.2.3",
                "memory": "HBM Capacity(MB) : 65536",
            }[args[1] if args[0] == "-t" else args[0]]

        with patch.object(hardware_ascend, "smi", side_effect=smi):
            devices, links, _ = hardware_ascend.AscendBackend().discover_devices([0, 1])
        self.assertEqual(devices["0"]["chip_family"], "910B")
        self.assertEqual(devices["1"]["chip_family"], "950")
        adapter = hardware_ascend.AscendBackend()
        self.assertEqual(adapter.link_cost("UB", devices["1"]["chip_family"]), 1)
        self.assertEqual(adapter.link_cost("UB"), chips.GENERIC_LINK_COST["UB"])


if __name__ == "__main__":
    unittest.main()

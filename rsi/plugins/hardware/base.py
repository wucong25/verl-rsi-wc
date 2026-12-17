"""Hardware backend contract for inventory, transfer probes, and placement search."""

from abc import ABC, abstractmethod


class HardwareBackend(ABC):
    @abstractmethod
    def discover_devices(self, devices):
        """Return normalized device records, directed links and the fabric source."""

    @abstractmethod
    def probe_h2d(self, device, nodes, size_mib, repeats):
        """Return measured samples for one destination and multiple source NUMA nodes."""

    @abstractmethod
    def read_hbm(self):
        """Return sampled HBM used in GiB keyed by logical device ID."""

    @abstractmethod
    def link_cost(self, link, family=None):
        """Assign a search cost to a reported fabric label, including an unknown label.

        ``family`` optionally names the chip family (see chips.py) so the cost
        can use that generation's fabric-label table.
        """

    @abstractmethod
    def rollout_order(self, devices, width):
        """Normalize an order to one accepted by the runtime within each replica."""


def backend(name="ascend"):
    if name == "ascend":
        from rsi.plugins.hardware.ascend import AscendBackend

        return AscendBackend()
    raise ValueError(f"Unknown hardware backend: {name}")

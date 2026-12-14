"""Load NeuroPAL structural scan folders as CZYX channel stacks.

A structural scan folder, as wb-live writes them under the imaging share,
holds one single-channel ``<prefix>_<channel>.tiff`` z-stack per laser /
filter preset, e.g. ``<run>/<run>_structuralScan_0/<run>_405.tiff``. The
folder's ``tiffreader.json`` is not read: across the share many describe a
different shape than the TIFFs beside them, and their Z is the functional
recording's step, not the scan's.

For single multichannel composite TIFFs (ImageJ ZCYX hyperstacks, such as
clef-apps-private's ``MultichannelZStackDataInterface`` writes) use
``stat_atlas.composite_tiff.load_composite_tiff``.

The channel table mirrors clef-apps-private's
``config/neuropal_structural/logic_config.yaml``: channel names are the
Micro-Manager "Channel" presets and colors the composite LUT colors, with
white the pan-neuronal channel.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Channel:
    name: str  # preset name, as in the file name / hyperstack label
    color: str  # LUT color: red, green, blue or white
    fluorophore: str


# Acquisition order of the innovation core NeuroPAL scan.
NEUROPAL_CHANNELS: tuple[Channel, ...] = (
    Channel("405", "blue", "mTagBFP2"),
    Channel("561-700-75m", "red", "mNeptune2.5"),
    Channel("488-700-75m", "green", "CyOFP1.5"),
    Channel("561", "white", "TagRFP-T"),
)

# Innovation core spinning disk, 40x water objective, 1x1 binning (the only
# 40x setup in the share's run metadata). The TIFFs carry no pixel size;
# 0.1604 um/px is the scope's Micro-Manager calibration for that objective
# (PixelSize_um,Res40xwater in focolab/wb-live mm_scripts/CSUW1-LDI-Polygon.cfg,
# the config every run names). wb-live takes NeuroPAL structural scans as 40
# planes at 1 um steps.
DEFAULT_XY_UM = 0.1604
DEFAULT_Z_UM = 1.0


@dataclass
class StructuralScan:
    """A multichannel z-stack.

    data: (C, Z, Y, X) uint16, channels in ``channels`` order
    channels: channel table, one entry per data channel
    xy_um, z_um: voxel size in microns
    source: folder it was read from
    """

    data: NDArray[np.uint16]
    channels: tuple[Channel, ...]
    xy_um: float
    z_um: float
    source: Path

    @property
    def channel_names(self) -> list[str]:
        return [c.name for c in self.channels]

    @property
    def spacing_um(self) -> tuple[float, float, float]:
        """Voxel size in (z, y, x) order, matching the data axes."""
        return (self.z_um, self.xy_um, self.xy_um)

    def channel(self, key: str) -> NDArray[np.uint16]:
        """(Z, Y, X) stack of the channel with this name or color."""
        for i, c in enumerate(self.channels):
            if key in (c.name, c.color):
                return self.data[i]
        raise KeyError(f"No channel named or colored {key!r} in {self.channel_names}")

    def rgbw(self) -> NDArray[np.uint16]:
        """(4, Z, Y, X) stack ordered red, green, blue, white (NeuroPAL order)."""
        return np.stack([self.channel(c) for c in ("red", "green", "blue", "white")])


def _read_zyx(path: Path) -> NDArray[np.uint16]:
    import tifffile

    data = tifffile.imread(path)
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a (Z, Y, X) stack, got shape {data.shape}")
    return data


def load_split_channels(
    folder: str | PathLike[str],
    channels: Sequence[Channel] = NEUROPAL_CHANNELS,
    xy_um: float = DEFAULT_XY_UM,
    z_um: float = DEFAULT_Z_UM,
) -> StructuralScan:
    """Read one ``*_<channel>.tiff`` per channel from a structural scan folder.

    Files for other presets in the folder (e.g. 488, 639) are ignored.
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"{folder} does not exist")
    if not folder.is_dir():
        raise NotADirectoryError(
            f"{folder} is not a structural scan folder; for a composite TIFF "
            "use stat_atlas.composite_tiff.load_composite_tiff"
        )
    stacks: list[NDArray[np.uint16]] = []
    for ch in channels:
        matches = sorted(folder.glob(f"*_{ch.name}.tiff")) + sorted(
            folder.glob(f"*_{ch.name}.tif")
        )
        matches = [m for m in matches if not m.name.startswith("._")]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one file for channel {ch.name!r} in {folder}, found {len(matches)}"
            )
        stacks.append(_read_zyx(matches[0]))

    shapes = {s.shape for s in stacks}
    if len(shapes) != 1:
        raise ValueError(f"Channel stacks in {folder} differ in shape: {shapes}")
    return StructuralScan(np.stack(stacks), tuple(channels), xy_um, z_um, folder)

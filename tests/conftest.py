"""共用的測試工具：產生仿 CROHME 2014 格式的假 InkML。"""

from pathlib import Path

import pytest

_TEMPLATE = """<ink xmlns="http://www.w3.org/2003/InkML">
<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/></traceFormat>
{truth}<annotation type="UI">{name}</annotation>
{traces}
<traceGroup xml:id="g0">
  <annotation type="truth">Segmentation</annotation>
  <traceGroup xml:id="g1">
    <annotation type="truth">x</annotation><traceView traceDataRef="0"/>
  </traceGroup>
</traceGroup>
</ink>
"""

# 一個「x」加一條橫線，座標單位故意很大（像 CROHME 的平板座標）、y 向下
DEFAULT_INK = [
    [(1000, 1000), (1300, 1500), (1600, 2000)],
    [(1600, 1000), (1000, 2000)],
    [(1800, 1500), (2600, 1500)],
]


def make_inkml(
    path: Path,
    truth: str | None = "$x-1$",
    ink: list[list[tuple[float, float]]] | None = None,
    time_channel: bool = False,
) -> Path:
    ink = DEFAULT_INK if ink is None else ink
    traces = []
    for i, stroke in enumerate(ink):
        pts = ", ".join(
            f"{x} {y}" + (f" {j}" if time_channel else "") for j, (x, y) in enumerate(stroke)
        )
        traces.append(f'<trace id="{i}">\n{pts}\n</trace>')
    truth_xml = "" if truth is None else f'<annotation type="truth">{truth}</annotation>\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _TEMPLATE.format(truth=truth_xml, name=path.stem, traces="\n".join(traces)),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def inkml_writer():
    return make_inkml

"""A page with the two loss curves. Open live.html during the training: it refreshes by itself."""

import html
from pathlib import Path

WIDTH, HEIGHT, LEFT, TOP = 760, 320, 56, 16
STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 16px;color:#1c2b33}
svg{width:100%;height:auto}text{font-size:12px;fill:#5b6b73}.key b{font-weight:600}"""


def chart(rows: list[dict], total: int) -> str:
    """The training loss and the check loss as SVG, with the best save marked."""
    values = [r[k] for r in rows for k in ("train_loss", "check_loss")]
    low, high = min(values), max(values)
    margin = (high - low) * 0.1 or 0.1
    low, high = low - margin, high + margin

    def x(step: float) -> float:
        """Training step to a place on the picture."""
        return LEFT + step / total * WIDTH

    def y(value: float) -> float:
        """Loss to a place on the picture: high losses are at the top."""
        return TOP + (high - value) / (high - low) * HEIGHT

    parts = []
    for i in range(5):
        value = low + (high - low) * i / 4
        parts.append(
            f'<line x1="{LEFT}" x2="{LEFT + WIDTH}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="#dfe7ea"/>'
        )
        parts.append(f'<text x="{LEFT - 8}" y="{y(value) + 4:.1f}" text-anchor="end">{value:.2f}</text>')
        step = total * i / 4
        parts.append(f'<text x="{x(step):.1f}" y="{TOP + HEIGHT + 22}" text-anchor="middle">{step:.0f}</text>')
    for key, colour in (("train_loss", "#9db2bb"), ("check_loss", "#0f7b8a")):
        points = " ".join(f"{x(r['step']):.1f},{y(r[key]):.1f}" for r in rows)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2.5"/>')
    best = min(rows, key=lambda r: r["check_loss"])
    parts.append(f'<circle cx="{x(best["step"]):.1f}" cy="{y(best["check_loss"]):.1f}" r="5" fill="#d9480f"/>')
    size = f"0 0 {LEFT + WIDTH + 16} {TOP + HEIGHT + 32}"
    return f'<svg viewBox="{size}" xmlns="http://www.w3.org/2000/svg" role="img">{"".join(parts)}</svg>'


def write_page(path: Path, name: str, rows: list[dict], total: int) -> None:
    """Write the page again after every save. The browser loads it again every 30 seconds."""
    last, best = rows[-1], min(rows, key=lambda r: r["check_loss"])
    path.write_text(
        f"""<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>{html.escape(name)}</title><style>{STYLE}</style>
<h1>{html.escape(name)}</h1><p>Step {last["step"]:.0f} of {total}. Lowest check loss: {best["check_loss"]:.3f}
at step {best["step"]:.0f}.</p>{chart(rows, total)}
<p class="key"><b style="color:#6f8792">Training loss</b>: clips it learns from.
<b style="color:#0f7b8a">Check loss</b>: clips it never learns from. 
<b style="color:#d9480f">Dot</b>: best save so far.</p>""",
        encoding="utf-8",
    )

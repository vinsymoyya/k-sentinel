"""Generate the two README walkthroughs from K-Sentinel's own operators and policy."""
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ksentinel.assurance.policy import interpret
from ksentinel.audit import audit_reconstruction
from ksentinel.core import fft, ifft, phantom

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "readme"
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
BG, PANEL, EDGE = "#101925", "#192637", "#40596f"
INK, MUTED, CYAN, AMBER, VIOLET = "#f0f5fe", "#c1cee0", "#66ddf4", "#ffcf7b", "#c5b6ff"
DIMS = (960, 380)


def font(size, bold=False, mono=False):
    face = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(str(FONTS / (face + ("-Bold" if bold else "") + ".ttf")), size)


def text(draw, pos, value, size, color=INK, bold=False, mono=False):
    face = font(size, bold, mono)
    for line in value.splitlines():
        assert pos[0] + face.getlength(line) < DIMS[0] - 18, value
    draw.multiline_text(pos, value, fill=color, font=face, spacing=8)


def card(draw, bounds, outline=EDGE):
    draw.rounded_rectangle(bounds, radius=12, fill=PANEL, outline=outline, width=2)


def layout(kicker, title, index, total):
    image = Image.new("RGB", DIMS, BG)
    draw = ImageDraw.Draw(image)
    text(draw, (31, 18), kicker, 15, color=CYAN, bold=True)
    text(draw, (31, 43), title, 28, bold=True)
    for i in range(total):
        x = 31 + i * 25
        draw.rounded_rectangle((x, 346, x + 17, 352), radius=3, fill=CYAN if i == index else EDGE)
    text(draw, (31 + total * 25 + 5, 336), f"{index + 1}/{total}", 15, MUTED, mono=True)
    return image, draw


def patch_tile(image, size=142):
    grey = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(grey).resize((size, size), Image.Resampling.NEAREST).convert("RGB")


def signed_error(candidate, reference):
    error = (candidate - reference).real
    return .5 + .5 * error / abs(error).max()


def audit_frames():
    # Reproducible teaching fixture, independent of the released experimental counts.
    reference = phantom(117)
    kspace = fft(reference)
    initial = np.array([8, 15, 21, 25, 29, 30, 31, 32, 33, 34, 37, 39, 45, 49, 53, 56])
    held = np.array([12, 23, 41, 58])
    k_initial = np.zeros_like(kspace)
    k_initial[:, initial] = kspace[:, initial]
    row = np.arange(64)
    envelope = .24 * np.exp(-((row - 33) / 7) ** 2) * np.exp(1j * row * .28)
    candidates = []
    for column in (held[2], 48):
        delta = np.zeros_like(kspace)
        delta[:, column] = envelope
        candidate = reference + ifft(delta)
        np.testing.assert_allclose(fft(candidate)[:, initial], kspace[:, initial], atol=1e-12)
        audit = audit_reconstruction(candidate, held, kspace[:, held], np.ones(39), .02)
        candidates.append((candidate, audit))
    assert candidates[0][1]["flagged"] and not candidates[1][1]["flagged"]
    stages = [
        ("Acquire initial k-space", "Only the cyan columns go to reconstruction.\nThe future audit samples are held back.", abs(reference), "Synthetic reference", None),
        ("Freeze the reconstruction", "This zero-filled example uses only initial samples.\nNo held-out values are used to produce it.", abs(ifft(k_initial)), "Zero-filled image", None),
        ("Open four independent audit columns", "Gold columns are compared with the frozen image’s\nFourier predictions. Calibration sets the flag cutoff.", abs(ifft(k_initial)), "Frozen image", -1),
        ("A sampled error is flagged", "In this separate control, the injected error\nintersects a held-out column and preserves the\ninitial measurements.", signed_error(candidates[0][0], reference), "Signed error", held[2]),
        ("An unsampled error escapes the audit", "The injected error falls outside both sets.\nThe image changed, but the audit cannot see it.", signed_error(candidates[1][0], reference), "Signed error", 48),
    ]
    lookup = set(initial)
    for i, (title, summary, pixels, caption, shown) in enumerate(stages):
        frame, draw = layout("SYNTHETIC MRI WALKTHROUGH", title, i, len(stages))
        card(draw, (31, 92, 257, 303))
        card(draw, (272, 92, 465, 303))
        card(draw, (480, 92, 929, 303))
        text(draw, (47, 109), "k-space columns", 16, bold=True)
        text(draw, (289, 109), caption, 15, bold=True)
        for j in range(64):
            x = 48 + j * 3
            color = CYAN if j in lookup else (AMBER if i >= 2 and j in held else "#32445e")
            draw.rectangle((x, 141, x + 1, 242), fill=color)
        if shown is not None and shown >= 0:
            x = 48 + int(shown) * 3
            draw.polygon([(x - 5, 135), (x + 6, 135), (x, 143)], VIOLET)
            text(draw, (47, 252), "▼ Injected error column", 13, VIOLET)
        frame.paste(patch_tile(pixels), (296, 142))
        text(draw, (499, 119), summary, 16)
        text(draw, (499, 206), ["16 of 64 initial columns", "Holdout still hidden", "16 initial + 4 audit columns",
                                "FLAGGED", "UNFLAGGED"][i],
             19, CYAN if i < 3 else AMBER, bold=True)
        text(draw, (499, 253), "Fixed synthetic example", 14, MUTED)
        yield frame


def routing_frames():
    base = {"task": "explain_audit", "sampling_pattern": "random", "acceleration": 4,
            "audit": {"flagged": False, "p_value": .16129, "alpha": .05, "calibration": "matched"}}
    examples = [
        ("T2, R4", "Matched", base | {"sequence": "T2"}, "Report measured disagreement and its limits."),
        ("FLAIR, R4", "Matched", base | {"sequence": "FLAIR"}, "A documented failure setting goes to research review."),
        ("T2, R4", "Unknown", base | {"sequence": "T2", "audit": base["audit"] | {"calibration": "unknown"}},
         "Calibration is unknown, so the tool abstains."),
    ]
    routes = ("audit_only", "research_review", "abstain")
    for i, (setting, calibration, payload, caption) in enumerate(examples):
        result = interpret(payload)
        assert result["route"] == routes[i] and result["model_status"] == "not_called"
        frame, draw = layout("AUDIT ASSURANCE WALKTHROUGH", "Same audit value, different research route", i, len(examples))
        card(draw, (31, 92, 319, 273))
        text(draw, (49, 110), "Structured audit input", 18, bold=True)
        text(draw, (49, 148), f"{setting}\nAudit p = 0.16129\nCalibration: {calibration}", 17, MUTED, mono=True)
        draw.line((328, 183, 358, 183), fill=MUTED, width=2)
        draw.polygon([(352, 177), (361, 183), (352, 189)], MUTED)
        card(draw, (369, 92, 615, 273), VIOLET)
        text(draw, (386, 110), "Local decision rules", 17, bold=True)
        text(draw, (386, 149), "Audit status\nAcquisition setting\nCalibration match", 16, MUTED)
        draw.line((624, 183, 653, 183), fill=MUTED, width=2)
        draw.polygon([(648, 177), (657, 183), (648, 189)], MUTED)
        labels = ("Audit explanation", "Research review", "Abstain")
        for j, label in enumerate(labels):
            y = 92 + j * 62
            hot = i == j
            card(draw, (666, y, 929, y + 54), CYAN if hot else EDGE)
            text(draw, (687, y + 15), label, 17, CYAN if hot else MUTED, hot)
        text(draw, (32, 292), caption, 18, INK)
        text(draw, (662, 334), "No provider call", 16, MUTED, mono=True)
        yield frame


def write_gif(name, frames, duration):
    frames = list(frames)
    frames[0].save(OUTPUT / name, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True, disposal=2)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_gif("fourier-audit.gif", audit_frames(), [2200, 2300, 2600, 2600, 3400])
    write_gif("assurance-routing.gif", routing_frames(), [2600, 2900, 3300])

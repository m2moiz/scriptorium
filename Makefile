# Makefile — Fourier-Drawing verification harness
CARGO ?= cargo
FIXTURE ?= circle

.PHONY: verify build clean verify-real verify-real-smoke final-render lint mp4 mp4-bare gif ship ship-all

# Subject selection. `make ship` defaults to batman; override with
# `make ship SUBJECT=pikachu` or `make ship-all` to render every subject
# that has an input under inputs/.
SUBJECT ?= batman
SUBJECT_INPUT := $(or $(wildcard inputs/$(SUBJECT).png),$(wildcard inputs/$(SUBJECT).jpg),$(wildcard inputs/$(SUBJECT).jpeg))
SUBJECT_OUT := out/$(SUBJECT)

# Per-subject backend override. Default is rembg (learned U2Net). Stylized
# cartoons with strong black outlines (Pikachu) work better with Otsu
# threshold — rembg fragments the mask along thin color boundaries, leaving
# the ears disconnected from the head and producing visible jump-segments
# in the trace. Threshold respects the artist's outlines and produces a
# single connected silhouette.
SHIP_BACKEND_pikachu := threshold
SHIP_BACKEND := $(or $(SHIP_BACKEND_$(SUBJECT)),rembg)

build:
	$(CARGO) build

verify: build
	@mkdir -p work/verify/frames
	./target/debug/fourier-drawing \
		--input fixtures/$(FIXTURE).csv \
		--output work/verify/frames \
		--duration-s 35.0 \
		--fps 30
	@cp work/verify/frames/frame_1049.png work/verify/last_frame.png
	@cp work/verify/frames/frame_0420.png work/verify/composite_src.png
	@uv run --project scripts python scripts/pdiff.py \
		work/verify/composite_src.png \
		fixtures/targets/$(FIXTURE).png \
		--composite-out work/verify/composite.png \
		--score-out work/verify/score.txt
	@uv run --project scripts python scripts/seam_composite.py \
		work/verify/frames \
		work/verify/seam_composite.png
	@echo "verify: composite=work/verify/composite.png seam=work/verify/seam_composite.png score=$$(cat work/verify/score.txt)"

lint:
	$(CARGO) fmt --check
	$(CARGO) clippy --all-targets -- -D warnings

# Real-image preprocessor smoke test.
# Usage:
#     make verify-real INPUT=inputs/signature.png
#     make verify-real INPUT=foo.jpg BACKEND=birefnet PROMPT="the dog"
INPUT ?= inputs/signature.png
BACKEND ?= auto
PROMPT ?=

verify-real: build
	@if [ ! -f "$(INPUT)" ]; then \
		echo "ERROR: INPUT=$(INPUT) does not exist. Provide a real signature PNG."; \
		exit 1; \
	fi
	@mkdir -p work/verify-real/frames
	uv run python -m preprocess "$(INPUT)" --backend $(BACKEND) \
		$(if $(PROMPT),--prompt "$(PROMPT)",) \
		--debug-contours \
		--output work/verify-real/coeffs.csv
	@echo "preprocessor: produced work/verify-real/coeffs.csv"
	$(CARGO) build --release
	./target/release/fourier-drawing \
		--input work/verify-real/coeffs.csv \
		--output work/verify-real/frames \
		--duration-s 35.0 \
		--fps 30
	@cp work/verify-real/frames/frame_1049.png work/verify-real/last_frame.png
	@ffmpeg -y -framerate 30 -i work/verify-real/frames/frame_%04d.png \
		-c:v libx264 -pix_fmt yuv420p -movflags +faststart -loglevel warning \
		work/verify-real/output.mp4
	@echo "verify-real: last_frame=work/verify-real/last_frame.png"
	@echo "verify-real: video=work/verify-real/output.mp4"
	@echo "verify-real: open work/verify-real/output.mp4 to play"

# Smoke variant: synthesizes a circle PNG and runs the full pipeline.
# Use for CI self-verification when no real signature input is available.
verify-real-smoke: build
	@mkdir -p work/verify-real-smoke
	@uv run python -c "import cv2, numpy as np; img=np.full((512,512,3),255,dtype=np.uint8); cv2.circle(img,(256,256),150,(0,0,0),thickness=2); cv2.imwrite('work/verify-real-smoke/circle.png', img)"
	uv run python -m preprocess work/verify-real-smoke/circle.png --backend threshold \
		--output work/verify-real-smoke/coeffs.csv
	$(CARGO) build --release
	./target/release/fourier-drawing \
		--input work/verify-real-smoke/coeffs.csv \
		--output work/verify-real-smoke/frames \
		--duration-s 5.0 --fps 30
	@echo "verify-real-smoke: PASS — synthetic-circle pipeline end-to-end"

# Production-quality "ship" render at locked --n-coeffs 4096.
# Per-subject output lives under out/$(SUBJECT)/; default SUBJECT=batman.
final-render: build
	@if [ -z "$(SUBJECT_INPUT)" ]; then \
		echo "ERROR: no input file found for SUBJECT=$(SUBJECT) (tried inputs/$(SUBJECT).{png,jpg,jpeg})"; \
		exit 1; \
	fi
	@mkdir -p $(SUBJECT_OUT)/frames
	uv run python -m preprocess $(SUBJECT_INPUT) --backend $(SHIP_BACKEND) \
		--output $(SUBJECT_OUT)/coeffs.csv
	$(CARGO) build --release
	./target/release/fourier-drawing \
		--input $(SUBJECT_OUT)/coeffs.csv \
		--output $(SUBJECT_OUT)/frames \
		--n-coeffs 4096 \
		--duration-s 35.0 \
		--fps 30 \
		--width 1080
	@cp $(SUBJECT_OUT)/frames/frame_1049.png $(SUBJECT_OUT)/final.png
	@# Optional clean trace (no apparatus) for the slide+materialize end-card.
	@# Without it, end_card.py falls back to final.png and the apparatus is
	@# visible in the held frame — acceptable but slightly busier.
	@if [ -f $(SUBJECT_OUT)/frames/final-clean.png ]; then \
		cp $(SUBJECT_OUT)/frames/final-clean.png $(SUBJECT_OUT)/final-clean.png; \
		echo "final-render: $(SUBJECT_OUT)/final.png + $(SUBJECT_OUT)/final-clean.png"; \
	else \
		echo "final-render: $(SUBJECT_OUT)/final.png"; \
	fi

# Production MP4 = main animation (35s) + spatially-aligned end-card (2s) = 37s.
# Optional soundtrack: `make mp4 AUDIO=path/to.mp3` mixes audio with -shortest
# and a 1s afade-out so the audio settles before the cut.
mp4: final-render
	@mkdir -p $(SUBJECT_OUT)/endcard-frames
	@uv run --project scripts python scripts/end_card.py \
		--original $(SUBJECT_INPUT) \
		--render $(SUBJECT_OUT)/final.png \
		--out $(SUBJECT_OUT)/endcard-frames \
		--frames 60 --fade-frames 15
	@bash scripts/build_concat_list.sh $(SUBJECT_OUT)/frames $(SUBJECT_OUT)/endcard-frames > $(SUBJECT_OUT)/concat.txt
	@ffmpeg -y -f concat -safe 0 -i $(SUBJECT_OUT)/concat.txt \
		$(if $(AUDIO),-i "$(AUDIO)" -af "afade=out:st=36:d=1" -shortest,) \
		-vsync cfr -r 30 \
		-c:v libx264 -pix_fmt yuv420p -movflags +faststart \
		-preset slow -crf 18 -loglevel warning \
		$(SUBJECT_OUT)/final.mp4
	@bash scripts/ffprobe_assert.sh $(SUBJECT_OUT)/final.mp4
	@echo "mp4: $(SUBJECT_OUT)/final.mp4 (35s main + 2s endcard = 37s)$(if $(AUDIO), with audio: $(AUDIO),)"

# 35s main animation only, no end-card. Useful when iterating on the renderer
# before reaching ship-ready aesthetics.
mp4-bare: final-render
	@ffmpeg -y -framerate 30 -i $(SUBJECT_OUT)/frames/frame_%04d.png \
		-c:v libx264 -pix_fmt yuv420p -movflags +faststart \
		-preset slow -crf 18 -loglevel warning \
		$(SUBJECT_OUT)/final-bare.mp4
	@bash scripts/ffprobe_assert.sh $(SUBJECT_OUT)/final-bare.mp4
	@echo "mp4-bare: $(SUBJECT_OUT)/final-bare.mp4 (35s, no endcard)"

# README-bound GIF, 5MB-capped. Includes the main animation AND the 2s
# side-by-side end-card so the looped GIF tells the whole story (input →
# reconstruction → comparison) without needing the MP4.
#
# Encoding notes:
# - gifski per-frame palette beats ffmpeg single-palette quantization
# - Quality ladder 80→70→60→50 steps down until the file fits 5MB. Batman
#   (low contour detail) fits at 80; Pikachu (high contour detail + zigzag
#   tail) needs 70 or lower.
gif: final-render
	@mkdir -p docs/screenshots
	@gif_inputs="$(SUBJECT_OUT)/frames/*.png"; \
	if ls $(SUBJECT_OUT)/endcard-frames/*.png >/dev/null 2>&1; then \
		gif_inputs="$$gif_inputs $(SUBJECT_OUT)/endcard-frames/*.png"; \
	fi; \
	for q in 80 70 60 50; do \
		gifski --width 600 --fps 30 --quality $$q -o $(SUBJECT_OUT)/final.gif $$gif_inputs 2>/dev/null; \
		bytes=$$(wc -c < $(SUBJECT_OUT)/final.gif | tr -d ' '); \
		if [ "$$bytes" -le 5242880 ]; then \
			echo "gif: $(SUBJECT_OUT)/final.gif ($$(du -h $(SUBJECT_OUT)/final.gif | cut -f1), gifski --quality $$q)"; \
			cp $(SUBJECT_OUT)/final.gif docs/screenshots/$(SUBJECT).gif; \
			echo "gif: also at docs/screenshots/$(SUBJECT).gif"; \
			exit 0; \
		fi; \
		echo "  retry: quality=$$q produced $${bytes}B, over 5MB cap"; \
	done; \
	echo "FAIL: GIF exceeds 5MB even at quality 50" >&2; \
	exit 1

# Single-command ship umbrella. Refuses to complete unless both encodes and
# both assertions pass.
ship: mp4 gif
	@echo ""
	@echo "===================="
	@echo "  SHIP READY: $(SUBJECT)"
	@echo "===================="
	@echo "  MP4:  $$(du -h $(SUBJECT_OUT)/final.mp4 | cut -f1)  $(SUBJECT_OUT)/final.mp4"
	@echo "  GIF:  $$(du -h $(SUBJECT_OUT)/final.gif | cut -f1)  $(SUBJECT_OUT)/final.gif"
	@echo "  PNG:  $$(du -h $(SUBJECT_OUT)/final.png | cut -f1)  $(SUBJECT_OUT)/final.png"

# Build every subject that has an input under inputs/.
# Discovers subjects by stripping extensions from inputs/*.{png,jpg,jpeg}.
ship-all:
	@subjects=$$(ls inputs/ 2>/dev/null | grep -E '\.(png|jpg|jpeg)$$' | grep -v -E '\.debug\.' | grep -v '^signature\.' | sed -E 's/\.(png|jpg|jpeg)$$//' | sort -u); \
	for subj in $$subjects; do \
		echo ""; \
		echo "==== Building $$subj ===="; \
		$(MAKE) ship SUBJECT=$$subj || exit 1; \
	done

clean:
	rm -rf work/ target/

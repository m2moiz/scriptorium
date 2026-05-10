# Makefile — Fourier-Drawing verification harness
CARGO ?= cargo
FIXTURE ?= circle

.PHONY: verify build clean verify-real verify-real-smoke final-render lint mp4 mp4-bare gif ship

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

# Phase 3: real-image preprocessor verification.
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

# Phase 4: production-quality "ship" render at locked --n-coeffs 4096.
# Distinct from `verify-real` (debug-quality, n_coeffs=2048, fast iteration).
# Emits PNG frame sequence to out/frames/ + canonical last frame at out/final.png.
# MP4/GIF encoding lives in plan 04-02. (OUTPUT-04)
final-render: build
	@mkdir -p out/frames
	uv run python -m preprocess inputs/batman.png --backend rembg \
		--output out/coeffs.csv
	$(CARGO) build --release
	./target/release/fourier-drawing \
		--input out/coeffs.csv \
		--output out/frames \
		--n-coeffs 4096 \
		--duration-s 35.0 \
		--fps 30 \
		--width 1080
	@cp out/frames/frame_1049.png out/final.png
	@# CINEMA-09 hot-patch: clean (pre-finish) trace canvas for end_card.py
	@# Without this, end_card's finish layer is applied on top of the
	@# Rust-baked finish, producing a bbox-shaped double-finish halo during
	@# the slide+materialize transition. Optional — falls back to final.png
	@# if missing (e.g., for older renders or external coeff sources).
	@if [ -f out/frames/final-clean.png ]; then \
		cp out/frames/final-clean.png out/final-clean.png; \
		echo "final-render: out/final.png + out/final-clean.png"; \
	else \
		echo "final-render: out/final.png"; \
	fi

# Phase 5 plan 03: production MP4 encode = main animation (35s) + spatially-
# aligned end-card (2s) = 37s total. End-card on by default (CINEMA-05).
# Optional soundtrack: `make mp4 AUDIO=path/to.mp3` mixes audio with -shortest
# and a 1s afade-out so the audio settles before the cut.
# Encode profile (libx264 / yuv420p / +faststart / preset slow / CRF 18) is
# locked per ROADMAP SC#1 and matches the Phase 4 mp4-bare target.
mp4: final-render
	@mkdir -p out/endcard-frames
	@uv run --project scripts python scripts/end_card.py \
		--original inputs/batman.png \
		--render out/final.png \
		--out out/endcard-frames \
		--frames 60 --fade-frames 15
	@bash scripts/build_concat_list.sh out/frames out/endcard-frames > out/concat.txt
	@ffmpeg -y -f concat -safe 0 -i out/concat.txt \
		$(if $(AUDIO),-i "$(AUDIO)" -af "afade=out:st=36:d=1" -shortest,) \
		-vsync cfr -r 30 \
		-c:v libx264 -pix_fmt yuv420p -movflags +faststart \
		-preset slow -crf 18 -loglevel warning \
		out/final.mp4
	@bash scripts/ffprobe_assert.sh out/final.mp4
	@echo "mp4: out/final.mp4 (35s main + 2s endcard = 37s)$(if $(AUDIO), with audio: $(AUDIO),)"

# Phase 4 backward-compat: 35s main animation only (no end-card). Use this
# when iterating on the renderer before reaching ship-ready aesthetics.
mp4-bare: final-render
	@ffmpeg -y -framerate 30 -i out/frames/frame_%04d.png \
		-c:v libx264 -pix_fmt yuv420p -movflags +faststart \
		-preset slow -crf 18 -loglevel warning \
		out/final-bare.mp4
	@bash scripts/ffprobe_assert.sh out/final-bare.mp4
	@echo "mp4-bare: out/final-bare.mp4 (35s, no endcard)"

# Phase 4 plan 02: README-bound GIF + 5MB size assertion (OUTPUT-02, OUTPUT-03).
# gifski per-frame palette > ffmpeg single-palette quantization (locked).
gif: final-render
	@# Quality 80 (not 90) per plan-04-02 fallback step 1: at 1080-frame Batman
	@# render, --quality 90 produced a 6.4MB GIF (22% over 5MB cap). Quality 80
	@# yields ~4.7MB and remains visually indistinguishable for the README hero.
	@gifski --width 600 --fps 30 --quality 80 -o out/final.gif out/frames/*.png
	@bash scripts/gif_size_check.sh out/final.gif
	@echo "gif: out/final.gif"

# Phase 4 plan 02: single-command ship umbrella. Refuses to complete unless
# both encodes and both assertions pass.
ship: mp4 gif
	@echo ""
	@echo "===================="
	@echo "  SHIP READY"
	@echo "===================="
	@echo "  MP4:  $$(du -h out/final.mp4 | cut -f1)  out/final.mp4"
	@echo "  GIF:  $$(du -h out/final.gif | cut -f1)  out/final.gif"
	@echo "  PNG:  $$(du -h out/final.png | cut -f1)  out/final.png"

clean:
	rm -rf work/ target/

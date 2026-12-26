.PHONY: deepfake-attack train-swap-detector eval-swap-detector setup backend frontend dev test test-models inference-test data seed evaluate train-detector attack-sim attack-report preflight volunteer-fake demo demo-stop admin-token

setup:
	cd backend && uv sync
	cd frontend && npm install

backend:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

# Needed in the UI to enroll, delete and read the attempt log (created on first backend start)
admin-token:
	@if [ -n "$$FACEGUARD_ADMIN_TOKEN" ]; then echo "$$FACEGUARD_ADMIN_TOKEN"; else cat data/admin_token; fi

frontend:
	cd frontend && npm run dev

dev:
	$(MAKE) -j2 backend frontend

test:
	cd backend && uv run pytest -m "not models" -q

test-models:
	cd backend && uv run pytest -m models -q

inference-test:
	cd backend && uv run python ../scripts/inference_test.py

data:
	cd backend && uv run python ../scripts/download_data.py

seed:
	cd backend && uv run python ../scripts/seed_enroll.py

evaluate:
	cd backend && uv run python ../scripts/evaluate.py

# Fine-tune the fake detector on DeepFakeFace (~25 min on Apple Silicon; needs `make data` first)
train-detector:
	cd backend && uv run python ../scripts/download_train.py --pairs 1500
	cd backend && uv run python ../scripts/train_detector.py crops
	cd backend && uv run python ../scripts/train_detector.py train --epochs 4 --degrade strong --out detector-dff-ft-lowres
	cd backend && uv run python ../scripts/train_detector.py eval

# Simulated presentation attacks on the login liveness challenge (no server)
attack-sim:
	cd backend && uv run python ../scripts/attack_sim.py

# Summarise logged login attempts (data/faceguard.db `attempts`) by attack_label
attack-report:
	cd backend && uv run python ../scripts/attack_report.py

# Final demo: check models, DB, servers and warm up the pipeline (run 15 min before presenting)
preflight:
	cd backend && uv run python ../scripts/preflight.py

# Final: face-swap deepfakes of an enrolled user (needs data/models/inswapper_128.onnx; see report/deepfake_attack.md)
volunteer-fake:
	cd backend && uv run python ../scripts/volunteer_deepfake.py $(if $(NAME),--name "$(NAME)")

deepfake-attack:
	cd backend && uv run python ../scripts/deepfake_attack.py

# Face-swap head on the ViT's features (needs inswapper_128.onnx + LFW/DFF from `make data`;
# ~20 min swaps + ~25 min features on 2 CPU cores). Artifact: data/models/swap-head/
train-swap-detector:
	cd backend && (OMP_NUM_THREADS=1 uv run python ../scripts/train_swap_detector.py swaps --splits train & \
		OMP_NUM_THREADS=1 uv run python ../scripts/train_swap_detector.py swaps --splits val test; wait)
	cd backend && uv run python ../scripts/train_swap_detector.py features
	cd backend && uv run python ../scripts/train_swap_detector.py train
	cd backend && uv run python ../scripts/train_swap_detector.py checks

# Before/after of the swap head on the deepfake attacks + genuine logins (report/swap_detector_eval.json)
eval-swap-detector:
	cd backend && uv run python ../scripts/eval_swap_detector.py

# Demo day: start servers (backend without auto-reload), wait, preflight, open Chrome
demo:
	./scripts/demo_start.sh

# Stop whatever is serving the backend (:8000) and frontend (:5173)
demo-stop:
	-lsof -ti tcp:8000 -sTCP:LISTEN | xargs kill 2>/dev/null
	-lsof -ti tcp:5173 -sTCP:LISTEN | xargs kill 2>/dev/null
	@echo "FaceGuard servers stopped."

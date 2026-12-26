# Convenience targets. Use CMake directly for additional configuration.
BUILD_DIR ?= build-release
JOBS ?= 4
.PHONY: all test gpu install
all:
	cmake -S . -B "$(BUILD_DIR)" -G Ninja -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
	cmake --build "$(BUILD_DIR)" --parallel $(JOBS)

test: all
	ctest --test-dir "$(BUILD_DIR)" -L cpu --output-on-failure

gpu: all
	ctest --test-dir "$(BUILD_DIR)" -L gpu --output-on-failure

install: all
	cmake --install "$(BUILD_DIR)"

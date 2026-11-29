.PHONY: build build-run unit-test benchmark cppcheck

BUILD_DIR ?= build
CMAKE ?= cmake

build:
	$(CMAKE) -S . -B $(BUILD_DIR) -G Ninja
	$(CMAKE) --build $(BUILD_DIR)

build-run: build
	$(BUILD_DIR)/radarsim

unit-test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

benchmark: build
	$(BUILD_DIR)/radarsim_benchmark

cppcheck:
	cppcheck --error-exitcode=1 --enable=warning,style,performance,portability --std=c++20 --language=c++ --suppress=missingIncludeSystem src

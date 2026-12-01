.PHONY: build-cpu build-cuda build-run-cpu build-run-cuda unit-test-cpu \
	unit-test-cuda benchmark-cpu benchmark-cuda run-demo cppcheck

build-cpu:
	cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DRADARSIM_ENABLE_CUDA=OFF
	cmake --build build-cpu

build-cuda:
	cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DRADARSIM_ENABLE_CUDA=ON
	cmake --build build-cuda

build-run-cpu: build-cpu
	./build-cpu/radarsim --cpu --frames 3

build-run-cuda: build-cuda
	./build-cuda/radarsim --gpu --frames 3

unit-test-cpu: build-cpu
	ctest --test-dir build-cpu --output-on-failure

unit-test-cuda: build-cuda
	ctest --test-dir build-cuda --output-on-failure

benchmark-cpu: build-cpu
	./build-cpu/radarsim_benchmark --cpu

benchmark-cuda: build-cuda
	./build-cuda/radarsim_benchmark --gpu

run-demo:
	@mkdir -p build-cpu
	@if $(MAKE) --no-print-directory --silent build-cpu >build-cpu/run-demo-build.log 2>&1; then \
		rm -f build-cpu/run-demo-build.log; \
	else \
		cat build-cpu/run-demo-build.log >&2; \
		rm -f build-cpu/run-demo-build.log; \
		exit 1; \
	fi
	@./build-cpu/radarsim --cpu --scenario scenarios/traffic_demo.json \
		--output-svg demo/traffic_demo.svg
	@./build-cpu/radarsim --cpu --scenario scenarios/approaching_point.json \
		--output-svg demo/approaching_point.svg
	@./build-cpu/radarsim --cpu --scenario scenarios/azimuth_sweep.json \
		--output-svg demo/azimuth_sweep.svg

cppcheck:
	cppcheck --error-exitcode=1 --enable=warning,style,performance,portability --std=c++20 --language=c++ --suppress=missingIncludeSystem src

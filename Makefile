# PACA Top-Level Build, Test, Verification & Install System
PREFIX       ?= /usr/local
DESTDIR      ?=
PACA_VERSION := 4.0.0
PORTABLE     ?= 0

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CC),default)
    CC := clang
  endif
  ifeq ($(origin CXX),default)
    CXX := clang++
  endif
  SHLIB_EXT  := dylib
  SHLIB_FILE := codec/libpaca.dylib
  RPATH_FLAG := -Wl,-rpath,$(CURDIR)/codec
else
  SHLIB_EXT  := so
  SHLIB_FILE := codec/libpaca.so
  RPATH_FLAG := -Wl,-rpath,$(CURDIR)/codec
endif

PYTHON ?= python3

ifneq ($(PORTABLE),0)
  ifneq ($(filter x86_64 amd64 AMD64,$(UNAME_M)),)
    CPU_FLAGS ?= -msse4.2
  else
    CPU_FLAGS ?=
  endif
else
  ifneq ($(filter arm64 aarch64 ARM64 AARCH64,$(UNAME_M)),)
    CPU_FLAGS ?= -mcpu=native
  else ifneq ($(filter x86_64 amd64 AMD64,$(UNAME_M)),)
    CPU_FLAGS ?= -march=native
  else
    CPU_FLAGS ?=
  endif
endif

.PHONY: all compiler codec test test-c test-cpp test-python test-rust test-go \
        verify bench bench-standard install uninstall clean help

all: compiler codec

compiler:
	$(MAKE) -C compiler lib CC="$(CC)" CPU_FLAGS="$(CPU_FLAGS)"

ifeq ($(UNAME_S),Darwin)
codec: compiler
	$(MAKE) -C codec all CC="$(CC)" CPU_FLAGS="$(CPU_FLAGS)" PORTABLE="$(PORTABLE)"
else
CODEC_CORE_SRCS := $(filter-out codec/paca_cli.c,$(wildcard codec/*.c))
CODEC_CORE_OBJS := $(CODEC_CORE_SRCS:.c=.o)
ifeq ($(PORTABLE),0)
  ifneq ($(filter arm64 aarch64 ARM64 AARCH64,$(UNAME_M)),)
    CODEC_CORE_OBJS += codec/paca_turbo_arm64.o
  endif
endif
CODEC_HDRS      := $(wildcard codec/*.h) $(wildcard compiler/*.h)
CODEC_CFLAGS    := -O3 $(CPU_FLAGS) -std=gnu11 -Wall -Wextra -Wshadow -fPIC -Icompiler -Icodec
ifeq ($(PORTABLE),1)
  CODEC_CFLAGS  += -DPACA_PORTABLE_C=1
endif
CODEC_LDFLAGS   := compiler/libpaca_jit.a -lm -pthread

codec/%.o: codec/%.c $(CODEC_HDRS)
	$(CC) $(CODEC_CFLAGS) -c $< -o $@

codec/paca_turbo_arm64.o: codec/paca_turbo_arm64.S
	$(CC) $(CODEC_CFLAGS) -c $< -o $@

$(SHLIB_FILE): $(CODEC_CORE_OBJS) | compiler
	$(CC) -shared -Wl,-soname,libpaca.so $(CODEC_CORE_OBJS) $(CODEC_LDFLAGS) -o $@

codec/paca: $(CODEC_CORE_OBJS) codec/paca_cli.o | compiler
	$(CC) $(CODEC_CORE_OBJS) codec/paca_cli.o $(CODEC_LDFLAGS) -o $@

codec: compiler $(SHLIB_FILE) codec/paca
endif

test: test-c test-cpp test-python test-rust test-go

test-c:
	@echo "==> [C CLI] Round-trip & corruption smoke test"
	@tmp=$$(mktemp -d) || exit 1; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf "PACA C CLI smoke test payload — repeated repeated repeated 0123456789\n" > "$$tmp/in.bin"; \
	./codec/paca -3 c "$$tmp/in.bin" "$$tmp/out.paca" \
		|| { echo "    FAIL (C CLI compress)"; exit 1; }; \
	./codec/paca d "$$tmp/out.paca" "$$tmp/dec.bin" \
		|| { echo "    FAIL (C CLI decompress)"; exit 1; }; \
	cmp -s "$$tmp/in.bin" "$$tmp/dec.bin" \
		|| { echo "    FAIL (C CLI round-trip)"; exit 1; }; \
	cp "$$tmp/out.paca" "$$tmp/bad.paca"; \
	printf '\377' | dd of="$$tmp/bad.paca" bs=1 seek=$$(($$(wc -c < "$$tmp/out.paca") - 1)) conv=notrunc 2>/dev/null; \
	if ./codec/paca d "$$tmp/bad.paca" "$$tmp/bad.bin" 2>/dev/null; then \
		echo "    FAIL (C CLI accepted a corrupted stream)"; exit 1; \
	fi; \
	echo "    PASS (C CLI round-trip)"

test-cpp:
	@echo "==> [C++17] Compiling and running bindings/cpp/test_cpp.cpp"
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Icodec -Ibindings/cpp \
		bindings/cpp/test_cpp.cpp -Lcodec -lpaca $(RPATH_FLAG) -o bindings/cpp/test_cpp
	./bindings/cpp/test_cpp

test-python:
	@echo "==> [Python] Running bindings/python/test_paca.py"
	$(PYTHON) bindings/python/test_paca.py

test-rust:
	@if command -v cargo >/dev/null 2>&1; then \
		echo "==> [Rust] Running cargo test (bindings/rust)"; \
		cargo test --manifest-path bindings/rust/Cargo.toml; \
	else \
		echo "==> [Rust] SKIP (cargo not found on PATH)"; \
	fi

test-go:
	@if command -v go >/dev/null 2>&1; then \
		echo "==> [Go] Running go test (bindings/go)"; \
		(cd bindings/go && go test -v ./...); \
	else \
		echo "==> [Go] SKIP (go not found on PATH)"; \
	fi

verify:
	bash scripts/verify_all.sh

bench:
	bash scripts/reproduce_benchmarks.sh --quick

bench-standard:
	bash scripts/reproduce_benchmarks.sh --silesia --enwik8

install: all
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -d "$(DESTDIR)$(PREFIX)/lib/pkgconfig"
	install -d "$(DESTDIR)$(PREFIX)/include"
	install -m 755 codec/paca "$(DESTDIR)$(PREFIX)/bin/paca"
	install -m 755 $(SHLIB_FILE) "$(DESTDIR)$(PREFIX)/lib/libpaca.$(SHLIB_EXT)"
ifeq ($(UNAME_S),Darwin)
	install_name_tool -id "$(PREFIX)/lib/libpaca.dylib" "$(DESTDIR)$(PREFIX)/lib/libpaca.dylib"
endif
	install -m 644 codec/paca.h "$(DESTDIR)$(PREFIX)/include/paca.h"
	install -m 644 bindings/cpp/paca.hpp "$(DESTDIR)$(PREFIX)/include/paca.hpp"
	sed -e "s|@PREFIX@|$(PREFIX)|g" \
	    -e "s|@LIBDIR@|$(PREFIX)/lib|g" \
	    -e "s|@INCLUDEDIR@|$(PREFIX)/include|g" \
	    -e "s|@VERSION@|$(PACA_VERSION)|g" \
	    paca.pc.in > "$(DESTDIR)$(PREFIX)/lib/pkgconfig/paca.pc"
	@echo "Installed PACA $(PACA_VERSION) to $(DESTDIR)$(PREFIX)"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/bin/paca"
	rm -f "$(DESTDIR)$(PREFIX)/lib/libpaca.$(SHLIB_EXT)"
	rm -f "$(DESTDIR)$(PREFIX)/include/paca.h"
	rm -f "$(DESTDIR)$(PREFIX)/include/paca.hpp"
	rm -f "$(DESTDIR)$(PREFIX)/lib/pkgconfig/paca.pc"

clean:
	$(MAKE) -C compiler clean
	$(MAKE) -C codec clean
	rm -f codec/*.o codec/libpaca.so codec/libpaca.dylib codec/paca
	rm -f bindings/cpp/test_cpp
	rm -rf bindings/rust/target build build-cmake

help:
	@echo "PACA Build Targets ($(UNAME_S)/$(UNAME_M), CC=$(CC), CPU_FLAGS='$(CPU_FLAGS)'):"
	@echo "  make all             Build libpaca_jit.a, libpaca.$(SHLIB_EXT), and paca CLI"
	@echo "  make PORTABLE=1 all  Build portable binaries without host-native CPU tuning"
	@echo "  make test            Run C, C++, Python, Rust, and Go binding tests"
	@echo "  make verify          Run full verification oracle + all binding suites"
	@echo "  make bench           Run reproducible local train/holdout benchmarks"
	@echo "  make bench-standard  Fetch (if needed) & benchmark Silesia + Enwik8"
	@echo "  make install         Install CLI, library, C/C++ headers, and pkg-config (PREFIX=$(PREFIX))"
	@echo "  make clean           Remove build artifacts"

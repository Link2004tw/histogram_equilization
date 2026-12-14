# Makefile -- portable build for g++/clang (Linux, macOS, MinGW).
# On Windows with MSVC use build.bat instead.
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
INCLUDES  = -Iinclude -Ithird_party
BUILD     = build
COMMON    = src/histeq_common.cpp src/image_io.cpp

.PHONY: all seq test run-test clean

all: seq test

seq: $(BUILD)/seq
test: $(BUILD)/test_seq

$(BUILD)/seq: $(COMMON) src/seq_main.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@

$(BUILD)/test_seq: $(COMMON) tests/test_seq.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@

run-test: $(BUILD)/test_seq
	cd $(BUILD) && ./test_seq

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

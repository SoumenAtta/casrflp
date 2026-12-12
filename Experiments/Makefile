PYTHON ?= python3
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wconversion

.PHONY: build
build: bin/exact_dp bin/local_search

bin/exact_dp: cpp/exact_dp.cpp
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/local_search: cpp/local_search.cpp
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@

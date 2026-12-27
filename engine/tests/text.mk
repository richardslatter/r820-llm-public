# make -f text.mk -j 9 -O check    about a minute; tests/ref must hold the captures (text_capture_*.py). FUZZ: seconds per fuzzer
CXX ?= g++
CXXFLAGS := -O2 -march=sandybridge -std=c++20 -Wall -Wextra
SAN := -g -O1 -march=sandybridge -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=undefined
B := ref/build
SRC := ../src/tokenizer.cpp ../src/chat.cpp ../src/grammar.cpp
TESTS := run-tok run-chat run-grammar
FUZZERS := run-fuzz-0 run-fuzz-1 run-fuzz-2 run-fuzz-3 run-fuzz-4 run-fuzz-5
FUZZ ?= 30
check: $(TESTS) $(FUZZERS)
$(TESTS): run-%: $(B)/text_% ; $< ref
$(FUZZERS): run-fuzz-%: $(B)/text_fuzz ; $< ref $(FUZZ) $*
$(B)/%.o: ../src/%.cpp $(wildcard ../src/*.h) ; @mkdir -p $(B); $(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/san_%.o: ../src/%.cpp $(wildcard ../src/*.h) ; @mkdir -p $(B); $(CXX) $(SAN) -c $< -o $@
$(B)/text_fuzz: text_fuzz.cpp $(SRC:../src/%.cpp=$(B)/san_%.o) ; $(CXX) $(SAN) $^ -o $@
$(B)/text_%: text_%.cpp $(SRC:../src/%.cpp=$(B)/%.o) ; $(CXX) $(CXXFLAGS) $^ -o $@
.PHONY: check $(TESTS) $(FUZZERS)
.SECONDARY:

# r820d. CPU code: g++ 15; CUDA: nvcc 12.4 with g++-13 as host compiler.
CXX = g++
FLAGS = -std=c++20 -O3 -g -march=sandybridge -mtune=sandybridge -Wall -Wextra -pthread
NVFLAGS = -std=c++17 -O3 -ccbin g++-13 --generate-code=arch=compute_61,code=sm_61 -Xcudafe --diag_suppress=177
CUDA = -L$(B) -lcudart_static -ldl -lrt
B = build
CORE = numa gguf model engine card
$(B)/%.o: src/%.cpp $(wildcard src/*.h) | $(B)
	$(CXX) $(FLAGS) -c $< -o $@
# $(B)/gpu.o is made by tests/run.sh: nvcc is on the R820 only
$(B):
	mkdir -p $(B)
$(B)/layers: tests/layers.cpp $(CORE:%=$(B)/%.o) $(B)/gpu.o
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)
$(B)/kern_test: tests/kern_test.cpp $(wildcard src/*.h) | $(B)
	$(CXX) $(FLAGS) $< -o $@
$(B)/bench: tests/bench.cpp $(CORE:%=$(B)/%.o) $(B)/gpu.o
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)
$(B)/draft_test: tests/draft_test.cpp $(CORE:%=$(B)/%.o) $(B)/gpu.o
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)
TEXT = tokenizer chat grammar
ALL = $(CORE) $(TEXT) session spec sampler http server main
$(B)/server.o: src/webui.html
include prompt.mk
$(B)/r820d: $(ALL:%=$(B)/%.o) $(B)/gpu.o $(PROMPT)
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)
$(B)/ppl: tests/ppl.cpp $(CORE:%=$(B)/%.o) $(B)/gpu.o
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)
$(B)/kld: tests/kld.cpp $(CORE:%=$(B)/%.o) $(B)/gpu.o
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)
$(B)/deep: tests/deep.cpp $(CORE:%=$(B)/%.o) $(B)/gpu.o $(PROMPT)
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)

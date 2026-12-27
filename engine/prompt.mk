# the prompt path; build/prompt_cu.o comes from src/prompt.cu as gpu.o does from gpu.cu
PROMPT = $(B)/prompt.o $(B)/prompt_cu.o $(B)/vision.o $(B)/picture.o $(B)/image.o
$(B)/prompt_test: tests/prompt_test.cpp $(CORE:%=$(B)/%.o) $(B)/tokenizer.o $(B)/gpu.o $(PROMPT)
	$(CXX) $(FLAGS) $^ -o $@ $(CUDA)

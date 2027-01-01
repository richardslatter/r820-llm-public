# make -f server.mk -j12 check       everything, the parts side by side
# make -f server.mk -j12 san tsan    the server parts with sanitizers
CXX ?= g++
BASE := -march=sandybridge -std=c++20 -Wall -Wextra -DWEBUI_HTML='"../src/webui.html"'
B := build_srv
OBJ := server_mock server numa http sampler tokenizer chat grammar picture image
HDR := $(wildcard ../src/*.h) server_stub.h
FLAGS_rel := -O2
FLAGS_san := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined
FLAGS_tsan := -O1 -g -fsanitize=thread
PARTS := shapes stream text queue side guard drop http slots misc load
SAMPLER := noise chain repeat state speed

check: $(PARTS:%=rel-%) $(SAMPLER:%=sampler-%)
san: $(PARTS:%=san-%)
tsan: $(PARTS:%=tsan-%)

define VARIANT
$(B)/$(1)/%.o: ../src/%.cpp $$(HDR) ; @mkdir -p $(B)/$(1); $$(CXX) $$(BASE) $$(FLAGS_$(1)) -c $$< -o $$@
$(B)/$(1)/%.o: %.cpp $$(HDR) ; @mkdir -p $(B)/$(1); $$(CXX) $$(BASE) $$(FLAGS_$(1)) -c $$< -o $$@
$(B)/$(1)/server.o: ../src/webui.html
$(B)/$(1)/mock: $$(OBJ:%=$(B)/$(1)/%.o) ; $$(CXX) $$(BASE) $$(FLAGS_$(1)) $$^ -o $$@ -pthread
$(1)-%: $(B)/$(1)/mock ; @timeout 170 python3 server_test.py $(B)/$(1)/mock ref/vocab.gguf $$*
endef
$(foreach v,rel san tsan,$(eval $(call VARIANT,$(v))))

$(B)/server_sampler: server_sampler.cpp ../src/sampler.cpp $(HDR) ; @mkdir -p $(B); $(CXX) $(BASE) -O2 server_sampler.cpp ../src/sampler.cpp -o $@
sampler-%: $(B)/server_sampler ; @$(B)/server_sampler $*
.PHONY: check san tsan
.SECONDARY:

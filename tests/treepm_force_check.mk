# Builds tests/treepm_force_check.cpp with the Makefile's compiler, flags and libraries and ./lamina's objects, whose
# version line needs src/build_info.cc.
#   make -f Makefile -f tests/treepm_force_check.mk TREEPM_CHECK_BIN=<path> <path>
# and <path>_emulated: its GPU path runs the Metal kernels on the CPU (tests/treepm_gpu_emulated.cc).
TREEPM_CHECK_BIN ?= treepm_force_check
TREEPM_CHECK_OBJS = $(filter-out %/lamina_main$(OBJ_EXT),$(LAMINA_OBJS)) $(LAMINA_WIN_OBJS)
$(TREEPM_CHECK_BIN): tests/treepm_force_check.cpp $(TREEPM_CHECK_OBJS)
	$(CC) $(LAMINA_FLAGS) $(BUILD_INFO_FLAGS) $(INCLUDES) $< $(SRC)/build_info.cc $(TREEPM_CHECK_OBJS) $(LAMINA_LIBS) -o $@
$(TREEPM_CHECK_BIN)_emulated: tests/treepm_force_check.cpp tests/treepm_gpu_emulated.cc metal/treepm.metal $(wildcard tests/metal_shim/*) $(TREEPM_CHECK_OBJS)
	$(CC) $(LAMINA_FLAGS) $(BUILD_INFO_FLAGS) -Itests/metal_shim $(INCLUDES) tests/treepm_force_check.cpp tests/treepm_gpu_emulated.cc $(SRC)/build_info.cc \
	    $(filter-out %/treepm_gpu$(OBJ_EXT),$(TREEPM_CHECK_OBJS)) $(LAMINA_LIBS) -o $@

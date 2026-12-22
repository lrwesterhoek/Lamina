# Builds tests/treepm_force_check.cpp with the Makefile's compiler, flags and libraries and ./lamina's objects.
#   make -f Makefile -f tests/treepm_force_check.mk TREEPM_CHECK_BIN=<path> <path>
TREEPM_CHECK_BIN ?= treepm_force_check
TREEPM_CHECK_OBJS = $(filter-out %/lamina_main$(OBJ_EXT),$(LAMINA_OBJS)) $(LAMINA_WIN_OBJS)
$(TREEPM_CHECK_BIN): tests/treepm_force_check.cpp $(TREEPM_CHECK_OBJS)
	$(CC) $(LAMINA_FLAGS) $(INCLUDES) $< $(TREEPM_CHECK_OBJS) $(LAMINA_LIBS) -o $@

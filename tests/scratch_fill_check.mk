# Builds tests/scratch_fill_check.cpp with PS-DTFE's own compiler, flags and libraries:
#   make -f Makefile -f tests/scratch_fill_check.mk SCRATCH_FILL_CHECK=<path> <path>
SCRATCH_FILL_CHECK ?= scratch_fill_check
$(SCRATCH_FILL_CHECK): tests/scratch_fill_check.cpp src/scratch_alloc.cc src/quantities.cc src/web_fields.cc
	$(CC) $(filter-out -MMD -MP,$(COMPILE_FLAGS_PS)) $(INCLUDES) $< $(DTFE_LIB) -o $@

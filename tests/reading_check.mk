# Builds tests/reading_check.cpp with the programs' own compiler, flags and libraries, once as DTFE and once as PS-DTFE sees the headers:
#   make -f Makefile -f tests/reading_check.mk READING_CHECK=<path> <path>-DTFE <path>-PS-DTFE
READING_CHECK ?= reading_check
$(READING_CHECK)-DTFE: tests/reading_check.cpp src/h5_rows.h src/particle_passes.h
	$(CC) $(filter-out -MMD -MP,$(COMPILE_FLAGS)) $(INCLUDES) $< $(DTFE_LIB) -o $@
$(READING_CHECK)-PS-DTFE: tests/reading_check.cpp src/h5_rows.h src/particle_passes.h
	$(CC) $(filter-out -MMD -MP,$(COMPILE_FLAGS_PS)) $(INCLUDES) $< $(DTFE_LIB) -o $@

# Makefile for DTFE and PS-DTFE on macOS and Linux (x86_64, arm64). Targets: DTFE, PS-DTFE, library, lamina, clean,
# check.
# Override paths and flags on the command line (GSL_PATH_OVERRIDE=, BOOST_PATH_OVERRIDE=, CC_OVERRIDE=,
# EXTRA_FLAGS=, BUILD_MODE=debug); see docs/building.md for the build options and dependencies.

# Detect operating system. Windows: MSYS2's UCRT64 shell (uname MINGW64_NT-...), or a cross build with
# TARGET_OS=windows (CC_OVERRIDE=x86_64-w64-mingw32-g++ WIN_PREFIX=<the libraries' prefix>); see docs/windows.md.
UNAME_S := $(shell uname -s)
ifneq ($(filter MINGW% MSYS% UCRT% CLANG%,$(UNAME_S)),)
    TARGET_OS ?= windows
endif

# Set platform-specific variables
ifeq ($(TARGET_OS),windows)
    PLATFORM := windows
    SHARED_EXT := .dll
    EXE_EXT := .exe
    OBJ_EXT := .o
else ifeq ($(UNAME_S),Darwin)  # macOS
    PLATFORM := macos
    SHARED_EXT := .dylib
    EXE_EXT :=
    OBJ_EXT := .o
else ifeq ($(UNAME_S),Linux)
    PLATFORM := linux
    SHARED_EXT := .so
    EXE_EXT :=
    OBJ_EXT := .o
else
    $(error Unsupported operating system: $(UNAME_S). Only macOS, Linux and Windows (MSYS2 UCRT64) are supported.)
endif

# Platform-specific library paths and compiler settings
ifeq ($(PLATFORM),macos)
    # macOS with Homebrew - detect architecture for correct paths
    ARCH := $(shell uname -m)
    ifeq ($(ARCH),arm64)
        # Apple Silicon (ARM64) - Homebrew installs to /opt/homebrew
        BREW_PREFIX = /opt/homebrew
    else
        # Intel (x86_64) - Homebrew installs to /usr/local
        BREW_PREFIX = /usr/local
    endif

    GSL_PATH   = $(BREW_PREFIX)/opt/gsl
    BOOST_PATH = $(BREW_PREFIX)/opt/boost
    CGAL_PATH  = $(BREW_PREFIX)/opt/cgal
    MPFR_PATH  = $(BREW_PREFIX)/opt/mpfr
    HDF5_PATH  = $(BREW_PREFIX)/opt/hdf5
    GMP_PATH   = $(BREW_PREFIX)/opt/gmp
    FFTW_PATH  = $(BREW_PREFIX)/opt/fftw

    # Try different compiler locations
    CC := $(shell which $(BREW_PREFIX)/opt/llvm/bin/clang++ 2>/dev/null || which clang++ 2>/dev/null || which g++ 2>/dev/null || echo "clang++")
else ifeq ($(PLATFORM),linux)
    # Linux: a cluster's EasyBuild or EESSI modules (module load ...) give each library's prefix as EBROOT<NAME>;
    # without them the system's packages in /usr (see scripts/cluster/ and docs/cluster.md)
    GSL_PATH   = $(or $(EBROOTGSL),$(shell pkg-config --variable=prefix gsl 2>/dev/null || echo "/usr"))
    BOOST_PATH = $(or $(EBROOTBOOST),/usr)
    CGAL_PATH  = $(or $(EBROOTCGAL),/usr)
    MPFR_PATH  = $(or $(EBROOTMPFR),/usr)
    HDF5_PATH  = $(or $(EBROOTHDF5),/usr)
    GMP_PATH   = $(or $(EBROOTGMP),/usr)
    FFTW_PATH  = $(or $(EBROOTFFTW),/usr)
    # Debian/Ubuntu keep the serial HDF5 headers in /usr/include/hdf5/serial, off the default path.
    HDF5_EXTRA_INC := $(if $(EBROOTHDF5),,$(firstword $(wildcard /usr/include/hdf5/serial)))
    HDF5_EXTRA_LIB := $(if $(EBROOTHDF5),,$(firstword $(wildcard /usr/lib/*/hdf5/serial)))
    CC := $(shell which g++ 2>/dev/null || which clang++ 2>/dev/null || echo "g++")
else ifeq ($(PLATFORM),windows)
    # MSYS2 (pacman -S mingw-w64-ucrt-x86_64-{toolchain,cgal,boost,hdf5,fftw,gsl,qt6-base,qt6-shadertools,libdeflate,blosc}):
    # every library under $MINGW_PREFIX (/ucrt64)
    WIN_PREFIX ?= $(or $(MINGW_PREFIX),/ucrt64)
    GSL_PATH   = $(WIN_PREFIX)
    BOOST_PATH = $(WIN_PREFIX)
    CGAL_PATH  = $(WIN_PREFIX)
    MPFR_PATH  = $(WIN_PREFIX)
    HDF5_PATH  = $(WIN_PREFIX)
    GMP_PATH   = $(WIN_PREFIX)
    FFTW_PATH  = $(WIN_PREFIX)
    CC := g++
endif

# Common utilities
MKDIR_P = mkdir -p
RM_RF = rm -rf

# Allow user override of library paths
GSL_PATH   := $(or $(GSL_PATH_OVERRIDE),$(GSL_PATH))
BOOST_PATH := $(or $(BOOST_PATH_OVERRIDE),$(BOOST_PATH))
CGAL_PATH  := $(or $(CGAL_PATH_OVERRIDE),$(CGAL_PATH))
MPFR_PATH  := $(or $(MPFR_PATH_OVERRIDE),$(MPFR_PATH))
HDF5_PATH  := $(or $(HDF5_PATH_OVERRIDE),$(HDF5_PATH))
GMP_PATH   := $(or $(GMP_PATH_OVERRIDE),$(GMP_PATH))
FFTW_PATH  := $(or $(FFTW_PATH_OVERRIDE),$(FFTW_PATH))
CC         := $(or $(CC_OVERRIDE),$(CC))


# paths for the object files, executables and library; o / o_ps hold the single-precision objects, o_d / o_ps_d the DOUBLE=1 ones
OBJ_DIR = ./o$(OBJ_SUFFIX)
OBJ_DIR_PS = ./o_ps$(OBJ_SUFFIX)
BIN_DIR = ./
LIB_DIR = ./
INC_DIR = ./DTFE_include

############################# Choose the compiler directives ##################################

############################# Overall options ##################################
# Common options shared by both standard DTFE and PS-DTFE builds
OPTIONS_COMMON =
#------------------------ set the number of spatial dimensions (2 or 3); 'make DTFE DIM=2'
# The dimension is part of the object-directory stamp, so switching it wipes the objects.
DIM ?= 3
ifeq ($(filter $(DIM),2 3),)
$(error DIM must be 2 or 3 (got '$(DIM)'))
endif
OPTIONS_COMMON += -DNO_DIM=$(DIM)
#------------------------ floating-point precision: 'make PS-DTFE DOUBLE=1' builds everything in double (Real = double)
# as a separate pair of binaries (DTFE-double / PS-DTFE-double, objects in o_d / o_ps_d). With METAL=1 the GPU kernels
# stay single precision: a double build hands them float copies and adds the float sums into its double grids.
DOUBLE ?= 0
ifeq ($(DOUBLE),1)
OPTIONS_COMMON += -DDOUBLE
PRECISION = double
PREC_BUILD_ARG = DOUBLE=1
BIN_SUFFIX = -double
OBJ_SUFFIX = _d
else ifeq ($(DOUBLE),0)
PRECISION = float
PREC_BUILD_ARG =
BIN_SUFFIX =
OBJ_SUFFIX =
else
$(error DOUBLE must be 0 or 1 (got '$(DOUBLE)'))
endif
# DIM=2 builds are a set of their own: DTFE-2d / PS-DTFE-2d (-2d-double with DOUBLE=1), objects in o_2d / o_ps_2d (_2d_d).
ifeq ($(DIM),2)
BIN_SUFFIX := -2d$(BIN_SUFFIX)
OBJ_SUFFIX := _2d$(OBJ_SUFFIX)
DIM_BUILD_ARG = DIM=2
else
DIM_BUILD_ARG =
endif

############################# Quantities to be computed ##################################
#------------------------ set which quantities can be computed (can save memory by leaving some out)
# Comment this line if you don't need to compute velocity and velocity related components
OPTIONS_COMMON += -DVELOCITY
# Comment this line if you don't need to interpolate additional fields stored in the scalar variable
OPTIONS_COMMON += -DSCALAR
# number of components of the scalar variable
OPTIONS_COMMON += -DNO_SCALARS=1

############################# Input and output operations default settings ##################################
# default input function (101 binary gadget, 105 HDF5 gadget, 111 text); the run-time option '--input-format' overrides it
OPTIONS_COMMON += -DINPUT_FILE_DEFAULT=105
# default unit of the input data (what is 1 Mpc in the data units); overridden by '--mpc-unit'
OPTIONS_COMMON += -DMPC_UNIT=1000
# default output function (101 binary, 111 text); the run-time option '--output-format' overrides it
OPTIONS_COMMON += -DOUTPUT_FILE_DEFAULT=101

############################# additional compiler options ##################################
# enable this option if to use OpenMP (share the workload between CPU cores sharing the same RAM)
OPTIONS_COMMON += -DOPEN_MP
# enable to check if the padding gives a complete Delaunay Tesselation of the region of interest
OPTIONS_COMMON += -DTEST_PADDING
# keeps the '--redshiftSpace' option registered; the shift is not implemented and the option refuses the run
OPTIONS_COMMON += -DREDSHIFT_SPACE

# Standard DTFE build: no PHASE_SPACE flag (triangulates in Eulerian space, standard density)
OPTIONS = $(OPTIONS_COMMON)

# PS-DTFE build: includes PHASE_SPACE flag (triangulates in Lagrangian space, multi-stream regions)
OPTIONS_PS = $(OPTIONS_COMMON) -DPHASE_SPACE

# ---- GPU backend (optional): METAL=1 on macOS/Apple Silicon only. It defines DTFE_GPU / PS_GPU and GPU_BACKEND_NAME,
# links the Metal host object and frameworks; the binary is run with '--gpu'. Without it the build is CPU-only.
GPU_MODE = off
ifeq ($(METAL),1)
GPU_MODE = metal
endif

DTFE_GPU_OBJS =
DTFE_GPU_L_OBJS =
PS_GPU_OBJS =
GPU_LIBS =
GPU_BUILD_ARG =

# The GPU kernels deposit into 3D cells: a DIM=2 build is CPU-only whatever backend is asked for.
ifeq ($(DIM),2)
ifneq ($(GPU_MODE),off)
$(info >> DIM=2: the GPU kernels are 3D only; this 2D build is CPU-only)
GPU_MODE = off
endif
endif
ifeq ($(GPU_MODE),metal)
OPTIONS    += -DDTFE_GPU -DGPU_BACKEND_NAME=\"Metal\"
OPTIONS_PS += -DPS_GPU -DGPU_BACKEND_NAME=\"Metal\"
DTFE_GPU_OBJS = $(OBJ_DIR)/dtfe_metal_host$(OBJ_EXT)
DTFE_GPU_L_OBJS = $(OBJ_DIR)/dtfe_metal_host_l$(OBJ_EXT)
PS_GPU_OBJS = $(OBJ_DIR_PS)/ps_metal_host$(OBJ_EXT)
GPU_LIBS = -framework Metal -framework Foundation
GPU_BUILD_ARG = METAL=1
endif

# A build must never mix GPU-mode and plain objects (they disagree about PS_GPU). The mode is stamped in the
# object dir; when it changes, all its objects are wiped first. '.build_mode' records the make argument
# ("METAL=1", empty for CPU-only) so tests can rebuild in the same mode: make PS-DTFE $$(cat o_ps/.build_mode)
.PHONY: ps_gpu_mode_check
ps_gpu_mode_check:
	@$(MKDIR_P) $(OBJ_DIR_PS)
	@if [ ! -f $(OBJ_DIR_PS)/.gpu_mode_$(GPU_MODE) ] || [ ! -f $(OBJ_DIR_PS)/.dim_$(DIM) ] || [ ! -f $(OBJ_DIR_PS)/.prec_$(PRECISION) ] || [ ! -f $(OBJ_DIR_PS)/.tbb_$(TBB_PS) ] || [ ! -f $(OBJ_DIR_PS)/.deflate_$(HAVE_LIBDEFLATE) ] || [ ! -f $(OBJ_DIR_PS)/$(FLAGS_STAMP) ] || { [ -n "$(FPC_STAMP)" ] && [ ! -f $(OBJ_DIR_PS)/$(FPC_STAMP) ]; }; then \
		echo ">> PS build mode is now '$(GPU_MODE)', $(DIM)D, $(PRECISION), $(BUILD_MODE) (flags $(FLAGS_SUM)), TBB=$(TBB_PS), libdeflate=$(HAVE_LIBDEFLATE)$(if $(FPC_STAMP),$(comma) no FMA contraction); wiping $(OBJ_DIR_PS) to avoid mixed objects"; \
		rm -f $(OBJ_DIR_PS)/*$(OBJ_EXT) $(OBJ_DIR_PS)/*.d $(OBJ_DIR_PS)/ps_deposit_msl.h $(OBJ_DIR_PS)/.gpu_mode_* $(OBJ_DIR_PS)/.dim_* $(OBJ_DIR_PS)/.prec_* $(OBJ_DIR_PS)/.tbb_* $(OBJ_DIR_PS)/.deflate_* $(OBJ_DIR_PS)/.fpc_* $(OBJ_DIR_PS)/.flags_* $(OBJ_DIR_PS)/.metal_mode_* $(OBJ_DIR_PS)/.build_mode; \
		touch $(OBJ_DIR_PS)/.gpu_mode_$(GPU_MODE) $(OBJ_DIR_PS)/.dim_$(DIM) $(OBJ_DIR_PS)/.prec_$(PRECISION) $(OBJ_DIR_PS)/.tbb_$(TBB_PS) $(OBJ_DIR_PS)/.deflate_$(HAVE_LIBDEFLATE) $(OBJ_DIR_PS)/$(FLAGS_STAMP) $(if $(FPC_STAMP),$(OBJ_DIR_PS)/$(FPC_STAMP)); \
		printf '%s' "$(strip $(GPU_BUILD_ARG) $(PREC_BUILD_ARG) $(TBB_BUILD_ARG) $(DIM_BUILD_ARG))" > $(OBJ_DIR_PS)/.build_mode; \
	fi

# Same guard for the standard build: the mode is stamped in o/ (which also holds the *_l library objects).
.PHONY: dtfe_gpu_mode_check
dtfe_gpu_mode_check:
	@$(MKDIR_P) $(OBJ_DIR)
	@if [ ! -f $(OBJ_DIR)/.gpu_mode_$(GPU_MODE) ] || [ ! -f $(OBJ_DIR)/.dim_$(DIM) ] || [ ! -f $(OBJ_DIR)/.prec_$(PRECISION) ] || [ ! -f $(OBJ_DIR)/.tbb_$(TBB_STD) ] || [ ! -f $(OBJ_DIR)/.deflate_$(HAVE_LIBDEFLATE) ] || [ ! -f $(OBJ_DIR)/$(FLAGS_STAMP) ] || { [ -n "$(FPC_STAMP)" ] && [ ! -f $(OBJ_DIR)/$(FPC_STAMP) ]; }; then \
		echo ">> DTFE build mode is now '$(GPU_MODE)', $(DIM)D, $(PRECISION), $(BUILD_MODE) (flags $(FLAGS_SUM)), libdeflate=$(HAVE_LIBDEFLATE)$(if $(FPC_STAMP),$(comma) no FMA contraction); wiping $(OBJ_DIR) to avoid mixed objects"; \
		rm -f $(OBJ_DIR)/*$(OBJ_EXT) $(OBJ_DIR)/*.d $(OBJ_DIR)/dtfe_deposit_msl.h $(OBJ_DIR)/.gpu_mode_* $(OBJ_DIR)/.dim_* $(OBJ_DIR)/.prec_* $(OBJ_DIR)/.tbb_* $(OBJ_DIR)/.deflate_* $(OBJ_DIR)/.fpc_* $(OBJ_DIR)/.flags_* $(OBJ_DIR)/.metal_mode_* $(OBJ_DIR)/.build_mode; \
		touch $(OBJ_DIR)/.gpu_mode_$(GPU_MODE) $(OBJ_DIR)/.dim_$(DIM) $(OBJ_DIR)/.prec_$(PRECISION) $(OBJ_DIR)/.tbb_$(TBB_STD) $(OBJ_DIR)/.deflate_$(HAVE_LIBDEFLATE) $(OBJ_DIR)/$(FLAGS_STAMP) $(if $(FPC_STAMP),$(OBJ_DIR)/$(FPC_STAMP)); \
		printf '%s' "$(strip $(GPU_BUILD_ARG) $(PREC_BUILD_ARG) $(DIM_BUILD_ARG))" > $(OBJ_DIR)/.build_mode; \
	fi

#------------------------ options usefull when using DTFE as a library
# uncomment the line to get access to a function that returns the Delaunay triangulation of the point set
OPTIONS_COMMON += -DTRIANGULATION


OPTIONS_COMMON += -DBOOST_TIMER_ENABLE_DEPRECATED
OPTIONS_COMMON += -DBOOST_ALLOW_DEPRECATED_HEADERS




###############  DO NOT MODIFY BELOW THIS LINE  ###########################
# do not modify below this line
SRC = ./src
# third-party headers come in by -isystem so their warnings stay out of the log. sysinc skips the compiler's own
# system folders (a Linux /usr/include): an explicit -isystem there moves them ahead of libstdc++'s headers,
# whose '#include_next <math.h>' then fails under GCC
sysinc = $(if $(filter /usr/include /usr/local/include $(if $(MINGW_PREFIX),$(MINGW_PREFIX)/include),$(abspath $(strip $(1)))),,-isystem $(strip $(1)))
# -L for a prefix's libraries: lib, and lib64 where a module stack keeps them there; none for /usr, whose libraries
# the linker finds anyway (an explicit -L/usr/lib would put the system's copies ahead of a module's)
syslib = $(if $(filter /usr,$(abspath $(strip $(1)))),,-L$(strip $(1))/lib $(if $(filter linux,$(PLATFORM)),$(if $(wildcard $(strip $(1))/lib64),-L$(strip $(1))/lib64)))
INCLUDES =
LIBRARIES =

# Library path setup
ifneq ($(strip $(GSL_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(GSL_PATH))/include)
    LIBRARIES += $(call syslib,$(GSL_PATH))
endif
ifneq ($(strip $(BOOST_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(BOOST_PATH))/include)
    LIBRARIES += $(call syslib,$(BOOST_PATH))
endif
ifneq ($(strip $(CGAL_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(CGAL_PATH))/include)
    LIBRARIES += $(call syslib,$(CGAL_PATH))
endif
ifneq ($(strip $(GMP_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(GMP_PATH))/include)
    LIBRARIES += $(call syslib,$(GMP_PATH))
endif
ifneq ($(strip $(MPFR_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(MPFR_PATH))/include)
    LIBRARIES += $(call syslib,$(MPFR_PATH))
endif
ifneq ($(strip $(HDF5_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(HDF5_PATH))/include)
    LIBRARIES += $(call syslib,$(HDF5_PATH))   # -lhdf5/-lhdf5_cpp added once via HDF5_LIBS (avoid duplicate-library linker warning)
    ifneq ($(strip $(HDF5_EXTRA_INC)),)
        INCLUDES += $(call sysinc,$(HDF5_EXTRA_INC))
    endif
    ifneq ($(strip $(HDF5_EXTRA_LIB)),)
        LIBRARIES += -L$(strip $(HDF5_EXTRA_LIB))
    endif
    OPTIONS += -DHDF5
    OPTIONS_PS += -DHDF5
endif
ifneq ($(strip $(FFTW_PATH)),)
    INCLUDES += $(call sysinc,$(strip $(FFTW_PATH))/include)
    LIBRARIES += $(call syslib,$(FFTW_PATH))
endif

# Compiler flags (same for both platforms)
# Build mode can be set with: make DTFE BUILD_MODE=debug
BUILD_MODE ?= release

ifeq ($(BUILD_MODE),debug)
    # Debug build: no optimization, with debug symbols and sanitizers
    BASE_CFLAGS = -O0 -g3 -DDEBUG $(OPTIONS)
    BASE_CFLAGS_PS = -O0 -g3 -DDEBUG $(OPTIONS_PS)
    # Add sanitizers for debug builds (catch memory errors, undefined behavior, etc.)
    SANITIZER_FLAGS = -fsanitize=address -fsanitize=undefined -fsanitize=leak
    DEBUG_FLAGS = $(SANITIZER_FLAGS) -fno-omit-frame-pointer
else
    # Release build: full optimization
    BASE_CFLAGS = -O3 -DNDEBUG $(OPTIONS)
    BASE_CFLAGS_PS = -O3 -DNDEBUG $(OPTIONS_PS)
    DEBUG_FLAGS =
endif

# macOS SDK pinning: Homebrew clang can derive a non-existent SDK after an OS update; pass an existing one
# explicitly as -isysroot. Empty on Linux. Override with MACOS_SDK_OVERRIDE.
MACOS_ISYSROOT =
ifeq ($(PLATFORM),macos)
    MACOS_SDK := $(or $(MACOS_SDK_OVERRIDE),$(shell s=$$(xcrun --show-sdk-path 2>/dev/null); \
        if [ -z "$$s" ] || [ ! -d "$$s" ]; then \
            s=$$(ls -d /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX*.sdk /Library/Developer/CommandLineTools/SDKs/MacOSX*.sdk 2>/dev/null | sort -V | tail -1); \
        fi; \
        [ -n "$$s" ] && [ -d "$$s" ] && printf '%s' "$$s"))
    ifneq ($(strip $(MACOS_SDK)),)
        MACOS_ISYSROOT := -isysroot $(MACOS_SDK)
    endif
endif

# Minimal compiler flags
# -Wno-deprecated-declarations: silences Boost.MultiArray's use of boost::array::assign() (third-party).
# -MMD -MP: each compile also writes a .d file with the real include graph (-MP adds phony targets so a deleted
# header cannot strand a stale .d), so header edits rebuild every affected object.
COMPILE_FLAGS = $(BASE_CFLAGS) -std=c++17 -Wno-psabi -Wno-cpp -Wno-deprecated-declarations -frounding-math -MMD -MP $(DEBUG_FLAGS) $(EXTRA_FLAGS) $(MACOS_ISYSROOT)
COMPILE_FLAGS_PS = $(BASE_CFLAGS_PS) -std=c++17 -Wno-psabi -Wno-cpp -Wno-deprecated-declarations -frounding-math -MMD -MP $(DEBUG_FLAGS) $(EXTRA_FLAGS) $(MACOS_ISYSROOT)
# NOTE: no -lboost_system: Boost.System is header-only since Boost 1.69.
# Boost's library names: plain, or tagged (Windows: MSYS2 names them -mt; Boost's own install adds the arch: -mt-x64)
BOOST_SFX := $(if $(filter windows,$(PLATFORM)),$(firstword $(foreach x,-mt-x64 -mt,$(if $(wildcard $(BOOST_PATH)/lib/libboost_program_options$(x).dll.a $(BOOST_PATH)/lib/libboost_program_options$(x).a),$(x)))),)
BASE_LIBS = -lboost_thread$(BOOST_SFX) -lboost_filesystem$(BOOST_SFX) -lboost_program_options$(BOOST_SFX) -lgsl -lgslcblas -lm -lgmp -lmpfr -lfftw3f -lfftw3
# FFTW's threads: their own libraries, or (a Windows build made --with-combined-threads) inside libfftw3[f]
FFTW_THREADS_LIBS := $(if $(and $(filter windows,$(PLATFORM)),$(if $(wildcard $(FFTW_PATH)/lib/libfftw3f_threads*),,1)),,-lfftw3f_threads -lfftw3_threads)
HDF5_LIBS = -lhdf5 -lhdf5_cpp
# An HDF5 built for MPI (the only one some cluster stacks have: EESSI's and EasyBuild's foss HDF5) includes mpi.h in
# hdf5.h and needs libmpi: take MPI's folders from Open MPI's compiler wrapper, or its module. Lamina itself does not
# use MPI.
HDF5_PARALLEL := $(if $(filter linux,$(PLATFORM)),$(if $(shell grep -s -l 'define H5_HAVE_PARALLEL 1' $(HDF5_PATH)/include/H5pubconf.h $(HDF5_EXTRA_INC)/H5pubconf.h),1,0),0)
ifeq ($(HDF5_PARALLEL),1)
    MPI_INC_DIRS := $(or $(shell mpicc --showme:incdirs 2>/dev/null),$(if $(EBROOTOPENMPI),$(EBROOTOPENMPI)/include),$(if $(EBROOTMPICH),$(EBROOTMPICH)/include))
    MPI_LIB_DIRS := $(or $(shell mpicc --showme:libdirs 2>/dev/null),$(if $(EBROOTOPENMPI),$(EBROOTOPENMPI)/lib),$(if $(EBROOTMPICH),$(EBROOTMPICH)/lib))
    INCLUDES  += $(foreach d,$(MPI_INC_DIRS),$(call sysinc,$(d))) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX
    LIBRARIES += $(foreach d,$(MPI_LIB_DIRS),-L$(d))
    HDF5_LIBS += -lmpi
endif
# zlib: the tessellation cache deflates its body (CGAL_triangulation/tessellation_cache.h).
BASE_LIBS += -lz

# libdeflate (optional): faster cache compression; the files stay plain gzip, so any build reads any cache.
# LIBDEFLATE=auto (default) uses it when found, LIBDEFLATE=0 forces zlib, LIBDEFLATE=1 requires it;
# LIBDEFLATE_PATH_OVERRIDE=/path points elsewhere.
LIBDEFLATE ?= auto
ifeq ($(PLATFORM),macos)
    LIBDEFLATE_PATH := $(or $(LIBDEFLATE_PATH_OVERRIDE),$(BREW_PREFIX)/opt/libdeflate)
else ifeq ($(PLATFORM),windows)
    LIBDEFLATE_PATH := $(or $(LIBDEFLATE_PATH_OVERRIDE),$(WIN_PREFIX))
else
    LIBDEFLATE_PATH := $(or $(LIBDEFLATE_PATH_OVERRIDE),$(EBROOTLIBDEFLATE),/usr)
endif
HAVE_LIBDEFLATE := 0
ifeq ($(LIBDEFLATE),1)
    HAVE_LIBDEFLATE := 1
endif
ifeq ($(LIBDEFLATE),auto)
    ifneq ($(wildcard $(LIBDEFLATE_PATH)/include/libdeflate.h),)
        HAVE_LIBDEFLATE := 1
    endif
endif
ifeq ($(HAVE_LIBDEFLATE),1)
    OPTIONS_COMMON += -DDTFE_HAVE_LIBDEFLATE
    ifneq ($(LIBDEFLATE_PATH),/usr)
        INCLUDES  += $(call sysinc,$(LIBDEFLATE_PATH)/include)
        BASE_LIBS += $(call syslib,$(LIBDEFLATE_PATH))
    endif
    BASE_LIBS += -ldeflate
endif

# c-blosc (optional): snapshots stored with HDF5's Blosc filter (Quijote, CAMELS) read without HDF5's plug-ins
# (src/hdf5_filters.h). BLOSC=auto (default) uses it when found, BLOSC=0 leaves it out, BLOSC=1 requires it;
# BLOSC_PATH_OVERRIDE=/path points elsewhere. Only the objects that read HDF5 snapshots (input_output, lamina's
# h5util) see it, and a stamp file rebuilds just those on a toggle.
BLOSC ?= auto
ifeq ($(PLATFORM),macos)
    BLOSC_PATH := $(or $(BLOSC_PATH_OVERRIDE),$(BREW_PREFIX)/opt/c-blosc)
else ifeq ($(PLATFORM),windows)
    BLOSC_PATH := $(or $(BLOSC_PATH_OVERRIDE),$(WIN_PREFIX))
else
    BLOSC_PATH := $(or $(BLOSC_PATH_OVERRIDE),$(EBROOTBLOSC),/usr)
endif
HAVE_BLOSC := $(if $(filter 1,$(BLOSC)),1,$(if $(filter auto,$(BLOSC)),$(if $(wildcard $(BLOSC_PATH)/include/blosc.h),1,0),0))
ifeq ($(HAVE_BLOSC),1)
    BLOSC_FLAGS = -DLAMINA_HAVE_BLOSC
    BLOSC_LIBS  = -lblosc
    ifneq ($(BLOSC_PATH),/usr)
        BLOSC_FLAGS += $(call sysinc,$(BLOSC_PATH)/include)
        BLOSC_LIBS  := $(call syslib,$(BLOSC_PATH)) $(BLOSC_LIBS)
    endif
    BASE_LIBS += $(BLOSC_LIBS)
endif

# TBB-parallel Delaunay insertion (CGAL Parallel_tag, CGAL_triangulation/triangulation.cpp); the result is the
# same Delaunay tessellation. 'auto': compiled in when tbb is installed; TBB=0 forces it off, TBB=1 requires it.
# The DT type changes with it, so o_ps/ is stamped and wiped on a toggle. Override the location with TBB_PATH_OVERRIDE=/path.
TBB ?= auto
ifeq ($(PLATFORM),macos)
    TBB_PATH := $(or $(TBB_PATH_OVERRIDE),$(BREW_PREFIX)/opt/tbb)
else ifeq ($(PLATFORM),windows)
    TBB_PATH := $(or $(TBB_PATH_OVERRIDE),$(WIN_PREFIX))
else
    TBB_PATH := $(or $(TBB_PATH_OVERRIDE),$(EBROOTTBB),/usr)
endif
TBB_PS := 0
# (oneTBB built by CMake for Windows names its import library tbb12)
TBB_LIB = $(if $(wildcard $(TBB_PATH)/lib/libtbb12.dll.a),-ltbb12,-ltbb)
ifeq ($(TBB),1)
    TBB_PS := 1
endif
ifeq ($(TBB),auto)
    ifneq ($(wildcard $(TBB_PATH)/include/tbb/task_arena.h $(TBB_PATH)/include/oneapi/tbb/task_arena.h),)
        TBB_PS := 1
    endif
endif
ifeq ($(TBB_PS),1)
    OPTIONS_PS   += -DPARALLEL_TRIANGULATION -DCGAL_LINKED_WITH_TBB
    INCLUDES     += $(call sysinc,$(TBB_PATH)/include)
    PS_TBB_LIBS  := $(call syslib,$(TBB_PATH)) $(TBB_LIB) -ltbbmalloc
    TBB_BUILD_ARG := $(if $(filter 1,$(TBB)),TBB=1,)
else
    PS_TBB_LIBS  :=
    TBB_BUILD_ARG := $(if $(filter 0,$(TBB)),TBB=0,)
endif
# TBB_STD: the same data structure in the STANDARD binaries and the library; follows TBB; TBB_STD=0 keeps the
# sequential insert. The DT type is part of the library's DTFE() signature, so a program linked against libDTFE
# must use the same defines: demo/examples/Makefile repeats this block (keep the two the same). o/ is stamped.
TBB_STD ?= $(TBB_PS)
ifeq ($(TBB_STD),1)
    OPTIONS      += -DPARALLEL_TRIANGULATION -DCGAL_LINKED_WITH_TBB
    INCLUDES     += $(call sysinc,$(TBB_PATH)/include)
    STD_TBB_LIBS := $(call syslib,$(TBB_PATH)) $(TBB_LIB) -ltbbmalloc
else
    STD_TBB_LIBS :=
endif

# Platform-specific OpenMP settings only
ifeq ($(PLATFORM),macos)
    COMPILE_FLAGS += -fopenmp=libomp
    COMPILE_FLAGS_PS += -fopenmp=libomp
else
    COMPILE_FLAGS += -fopenmp
    COMPILE_FLAGS_PS += -fopenmp
endif

# Native-CPU tuning of the interpolation hot loop. No -ffast-math, and with GCC no fused multiply-adds (below),
# so FP results stay bit-identical to a generic build. Override with ARCH_FLAGS=..., disable with ARCH_FLAGS=
ifeq ($(PLATFORM),macos)
    ifeq ($(ARCH),arm64)
        ARCH_FLAGS ?= -mcpu=native
    else
        ARCH_FLAGS ?= -march=native
    endif
else
    ARCH_FLAGS ?= -march=native
endif
COMPILE_FLAGS    += $(ARCH_FLAGS)
COMPILE_FLAGS_PS += $(ARCH_FLAGS)

# Windows (MinGW-w64): 64-bit off_t, lseek and stat; the POSIX calls the programs use come from src/win_compat.cc
# (posix_compat.h), linked into every program with src/win/lamina.rc (the manifest: UTF-8 code page, long paths).
# (--scratch-dir: src/scratch_alloc.cc maps self-deleting files through sections there.) WIN_RES: windres of the same
# toolchain as $(CC).
WIN_DEFS =
WIN_LIBS =
ifeq ($(PLATFORM),windows)
    WIN_DEFS = -D_FILE_OFFSET_BITS=64 -D_WIN32_WINNT=0x0A00 -D_USE_MATH_DEFINES -D_POSIX_THREAD_SAFE_FUNCTIONS=200112L
    WIN_RES ?= $(patsubst %g++,%windres,$(patsubst %g++-posix,%windres,$(lastword $(CC))))
    COMPILE_FLAGS    += $(WIN_DEFS)
    COMPILE_FLAGS_PS += $(WIN_DEFS)
    DTFE_GPU_OBJS += $(OBJ_DIR)/win_compat$(OBJ_EXT) $(OBJ_DIR)/lamina_res$(OBJ_EXT)
    PS_GPU_OBJS   += $(OBJ_DIR_PS)/win_compat$(OBJ_EXT) $(OBJ_DIR_PS)/lamina_res$(OBJ_EXT)
    WIN_LIBS = -lshell32
    GPU_LIBS += $(WIN_LIBS)
endif

# GCC fuses a*b + c (FMA) across statements by default where the target has FMA, so a value's last bit would depend
# on the optimizer; -ffp-contract=off rounds each product where the source writes it. Clang fuses only within
# one expression and is left as it is.
CC_IS_GCC := $(shell $(CC) --version 2>/dev/null | grep -qi 'free software foundation' && echo 1)
ifeq ($(CC_IS_GCC),1)
    COMPILE_FLAGS    += -ffp-contract=off
    COMPILE_FLAGS_PS += -ffp-contract=off
endif
# stamped in the object dirs (the mode checks above): objects compiled without the flag are wiped once.
FPC_STAMP := $(if $(filter 1,$(CC_IS_GCC)),.fpc_off,)
comma := ,
# BUILD_MODE, ARCH_FLAGS and EXTRA_FLAGS change every object: stamped in the object dirs (the mode and a checksum
# of the three), so a switch wipes the objects like a GPU-mode switch.
FLAGS_SUM := $(shell printf '%s' '$(subst ',,$(BUILD_MODE)|$(ARCH_FLAGS)|$(EXTRA_FLAGS))' | cksum | cut -d' ' -f1)
FLAGS_STAMP := .flags_$(BUILD_MODE)_$(FLAGS_SUM)

DTFE_INC = $(INCLUDES)

# Linking
ifeq ($(findstring -DHDF5,$(OPTIONS)),-DHDF5)
    DTFE_LIB = $(LIBRARIES) $(BASE_LIBS) $(HDF5_LIBS)   # OpenMP runtime auto-linked by -fopenmp; no -lomp / -lgomp (a duplicate-library warning)
else
    DTFE_LIB = $(LIBRARIES) $(BASE_LIBS)   # OpenMP runtime auto-linked by -fopenmp; no -lomp / -lgomp (a duplicate-library warning)
endif


# Build provenance (src/build_info.cc): recompiled on every link so the binary reports the revision and time
# it was linked at ('--version', and the 'Build:' line of every run log). Outside git the revision reads 'unknown'.
BUILD_REV  := $(shell git describe --always --dirty --abbrev=10 2>/dev/null || echo unknown)
BUILD_TIME := $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
BUILD_INFO_FLAGS = -DDTFE_BUILD_REV='"$(BUILD_REV)"' -DDTFE_BUILD_TIME='"$(BUILD_TIME)"'

# (every header these include goes with them: message.h reads env_knobs.h, user_options.h run_mode.h and fixed_units.h)
HEADERS_1 = DTFE.h define.h user_options.h particle_data.h quantities.h Pvector.h math_functions.h  message.h box.h miscellaneous.h interpolations.h env_knobs.h env_legacy.h run_mode.h fixed_units.h
HEADERS_2 = $(addprefix CGAL_triangulation/, CGAL_include_2D.h CGAL_include_3D.h vertexData.h particle_data_traits.h)

# Make's built-in rules are off: every object and binary here has its own rule, and make must never fall back on
# one of its own (e.g. '%: %.o' while it re-reads the .d files below).
.SUFFIXES:
%: %.o

# compiler-generated header dependencies (see -MMD -MP at COMPILE_FLAGS); wildcard expands to nothing on a fresh checkout
-include $(wildcard $(OBJ_DIR)/*.d)
-include $(wildcard $(OBJ_DIR_PS)/*.d)

# Declare phony targets
.PHONY: DTFE PS-DTFE library DTFE-build PS-DTFE-build library-build clean test-platform copy_headers set_directories set_directories_ps set_directories_2


############################# Objects ##################################
# One object per NAME.deps below: the standard programs in $(OBJ_DIR), the PS programs in $(OBJ_DIR_PS)
# (COMPILE_FLAGS_PS: -DPHASE_SPACE) and the library (position-independent *_l objects). NAME.deps lists an object's
# source first, then the files it is rebuilt for (under $(SRC)); the compiler's .d files complete the lists.
IO_SOURCES = $(addprefix io/, input_output.h gadget_reader_header.cc gadget_reader_binary.cc gadget_reader_HDF5.cc text_io.cc binary_io.cc) gadget_binary.h hdf5_filters.h
TRIANG_HEADERS = $(addprefix CGAL_triangulation/, triangulation_common.h triangulation_miscellaneous.h field_computation.h sample_eval.h padding_test.h my_function.h CGAL_include_2D.h CGAL_include_3D.h vertexData.h particle_data_traits.h) define.h particle_data.h user_options.h box.h quantities.h Pvector.h message.h math_functions.h miscellaneous.h ps_point_eval.h thread_count.h
# The parts of the three split units, relative to $(SRC): each root (DTFE.cpp, auto_tune.cc,
# CGAL_triangulation/ps_interpolation.cc) includes its parts in order and is still ONE object; a part is never
# compiled alone, so no object list may come from a glob. Set here, above the rules, because $(eval) expands NAME.deps where it runs.
# A name with a space (iCloud's copies, "setup 2.cc") comes out of wildcard as two words; the filter drops both.
parts_in = $(patsubst $(SRC)/%,%,$(filter $(SRC)/$(1)/%.cc,$(wildcard $(SRC)/$(1)/*.cc)))
DTFE_PARTS      = $(call parts_in,dtfe)
AUTO_TUNE_PARTS = $(call parts_in,auto_tune)
PS_INTERP_PARTS = $(call parts_in,CGAL_triangulation/ps_interpolation)
main.deps                     = main.cpp DTFE.h message.h user_options.h io/io.h interlacing.h
DTFE.deps                     = DTFE.cpp $(DTFE_PARTS) define.h particle_data.h user_options.h box.h quantities.h subpartition.h interpolations.h kdtree/kdtree2.hpp Pvector.h message.h miscellaneous.h auto_tune.h ps_point_eval.h web_fields.h
triangulation.deps            = CGAL_triangulation/triangulation.cpp $(TRIANG_HEADERS)
input_output.deps             = input_output.cc $(IO_SOURCES) user_options.h interpolations.h define.h quantities.h message.h particle_data.h box.h ps_point_eval.h
user_options.deps             = user_options.cc user_options.h define.h
quantities.deps               = quantities.cc quantities.h define.h
NGP_interpolation.deps        = NGP_interpolation.cc interpolations.h define.h
CIC_interpolation.deps        = CIC_interpolation.cc interpolations.h define.h grid_deposit_engine.h
TSC_interpolation.deps        = TSC_interpolation.cc interpolations.h define.h grid_deposit_engine.h
PCS_interpolation.deps        = PCS_interpolation.cc interpolations.h define.h grid_deposit_engine.h
SPH_interpolation.deps        = SPH_interpolation.cc interpolations.h define.h
interlacing.deps              = interlacing.cc interlacing.h define.h
random.deps                   = random.cc define.h user_options.h
# the derived velocity fields (divergence, shear, vorticity)
web_fields.deps               = web_fields.cc web_fields.h define.h user_options.h quantities.h message.h fftw_plans64.h
# the coarse and the fast-read copies made with the grids (it includes the sums of 'lamina coarse')
grid_copies.deps              = grid_copies.cc grid_copies.h field_table.h env_knobs.h output_staging.h analysis/copy_kernels.cc analysis/copy_kernels.h
# the auto-tuner's model (auto_tune.h is its interface: an edit of the model rebuilds this object only)
auto_tune.deps                = auto_tune.cc $(AUTO_TUNE_PARTS) auto_tune.h user_options.h define.h
# --scratch-dir out-of-core backing replaces the global operator new/delete, so it goes into the programs only;
# the library links scratch_alloc_stub (which refuses) instead
scratch_alloc.deps            = scratch_alloc.cc scratch_alloc.h
scratch_alloc_stub.deps       = scratch_alloc_stub.cc scratch_alloc.h
unaveraged_interpolation.deps = CGAL_triangulation/unaveraged_interpolation.cc $(TRIANG_HEADERS)
averaged_interpolation_1.deps = CGAL_triangulation/averaged_interpolation_1.cc CGAL_triangulation/gpu_host.h $(TRIANG_HEADERS)
averaged_interpolation_2.deps = CGAL_triangulation/averaged_interpolation_2.cc $(TRIANG_HEADERS)
ps_interpolation.deps         = CGAL_triangulation/ps_interpolation.cc $(PS_INTERP_PARTS) CGAL_triangulation/gpu_host.h CGAL_triangulation/mesh_deposit.h CGAL_triangulation/flat_delaunay.h CGAL_triangulation/flat_vectors.h CGAL_triangulation/ps_flat_partition.h $(TRIANG_HEADERS)
# the shared-face deposit (its driver and kernel: no CGAL)
mesh_deposit.deps             = CGAL_triangulation/mesh_deposit.cc CGAL_triangulation/mesh_deposit.h CGAL_triangulation/mesh_batch.h CGAL_triangulation/mesh_faces.h thread_count.h
# ... and a lattice's
lattice_faces.deps            = CGAL_triangulation/lattice_faces.cc CGAL_triangulation/lattice_faces.h CGAL_triangulation/mesh_batch.h CGAL_triangulation/mesh_faces.h
# the values at the cell centres
point_raster.deps             = CGAL_triangulation/point_raster.cc CGAL_triangulation/point_raster.h CGAL_triangulation/lattice_faces.h CGAL_triangulation/mesh_deposit.h
# the annihilation signal's sums over pairs of streams (no CGAL)
pair_sums.deps                = CGAL_triangulation/pair_sums.cc CGAL_triangulation/pair_sums.h CGAL_triangulation/exact_proj.h
# standard DTFE in one sweep
std_sweep.deps                = CGAL_triangulation/std_sweep.cc CGAL_triangulation/std_sweep.h CGAL_triangulation/mesh_deposit.h CGAL_triangulation/flat_delaunay.h gb_units.h thread_count.h
# the flat Delaunay tessellation, and its exact predicates
flat_delaunay.deps            = CGAL_triangulation/flat_delaunay.cc CGAL_triangulation/flat_delaunay.h CGAL_triangulation/flat_vectors.h
flat_predicates.deps          = CGAL_triangulation/flat_predicates.cc CGAL_triangulation/flat_delaunay.h
ps_point_eval.deps            = CGAL_triangulation/ps_point_eval.cc CGAL_triangulation/ps_point_eval_detail.h CGAL_triangulation/ps_point_flat.h $(TRIANG_HEADERS)
ps_serve.deps                 = CGAL_triangulation/ps_serve.cc CGAL_triangulation/ps_point_eval_detail.h CGAL_triangulation/ps_point_flat.h $(TRIANG_HEADERS)
ps_mean_streams.deps          = CGAL_triangulation/ps_mean_streams.cc $(TRIANG_HEADERS)
# '--ps-elements smooth': the smooth sheet through the particles (it includes lamina's batched Fourier transform)
smooth_sheet.deps             = smooth_sheet.cc smooth_sheet.h env_knobs.h analysis/batch_fft.cc analysis/batch_fft.h

# The objects in link order (the order fixes the binaries' layout). build_info, kdtree2 and r3d have rules of their own.
CC_STEMS     = user_options quantities NGP_interpolation CIC_interpolation TSC_interpolation PCS_interpolation SPH_interpolation interlacing random web_fields grid_copies
TRIANG_STEMS = unaveraged_interpolation averaged_interpolation_1 averaged_interpolation_2 ps_interpolation mesh_deposit lattice_faces point_raster flat_delaunay flat_predicates std_sweep pair_sums ps_point_eval ps_serve ps_mean_streams smooth_sheet
PROGRAM_HEAD = DTFE triangulation main kdtree2 r3d
PROGRAM_TAIL = $(CC_STEMS) scratch_alloc auto_tune input_output $(TRIANG_STEMS)
LIBRARY_OBJS = $(call objs,$(OBJ_DIR),DTFE_l triangulation_l kdtree2_l r3d scratch_alloc_stub_l $(addsuffix _l,$(CC_STEMS) auto_tune input_output $(TRIANG_STEMS)))
# $(call objs,DIR,NAMES): DIR/NAME$(OBJ_EXT) for each of NAMES
objs = $(patsubst %,$(1)/%$(OBJ_EXT),$(2))
# -fPIC for the library's objects (the *_l ones), nothing for the programs'
PIC = $(if $(filter windows,$(PLATFORM)),,$(if $(filter %_l$(OBJ_EXT),$@),-fPIC))

# $(call cxx_rule,OBJECT,NAME,FLAGS): OBJECT$(OBJ_EXT) from NAME's source, with the compile flags in the variable FLAGS
define cxx_rule
$(1)$(OBJ_EXT): $(addprefix $(SRC)/,$($(2).deps)) Makefile
	$$(CC) $$($(3)) $$(PIC) $$(DTFE_INC) -o $$@ -c $(SRC)/$(firstword $($(2).deps))
endef
$(foreach n,DTFE triangulation main $(PROGRAM_TAIL),$(eval $(call cxx_rule,$(OBJ_DIR)/$(n),$(n),COMPILE_FLAGS)))
$(foreach n,DTFE triangulation main $(PROGRAM_TAIL),$(eval $(call cxx_rule,$(OBJ_DIR_PS)/$(n),$(n),COMPILE_FLAGS_PS)))
$(foreach n,DTFE triangulation scratch_alloc_stub $(CC_STEMS) auto_tune input_output $(TRIANG_STEMS),$(eval $(call cxx_rule,$(OBJ_DIR)/$(n)_l,$(n),COMPILE_FLAGS)))

# the shared-face kernel may fuse its products (its sums are checked against the exact values, not against their bits); so may the
# flat tessellation, whose every doubtful sign goes to flat_predicates (which keeps CGAL's flags)
FAST_FLOAT = -ffp-contract=fast -fno-rounding-math -fno-math-errno
# (Windows keeps the stack to 16 bytes and gcc still spills 32-byte registers there with aligned moves: 16-byte ones instead)
FAST_FLOAT += $(if $(filter windows,$(PLATFORM)),-mno-avx)
$(foreach n,mesh_deposit lattice_faces point_raster flat_delaunay std_sweep pair_sums smooth_sheet,$(OBJ_DIR)/$(n)$(OBJ_EXT) $(OBJ_DIR)/$(n)_l$(OBJ_EXT)): COMPILE_FLAGS += $(FAST_FLOAT)
$(foreach n,mesh_deposit lattice_faces point_raster flat_delaunay std_sweep pair_sums smooth_sheet,$(OBJ_DIR_PS)/$(n)$(OBJ_EXT)): COMPILE_FLAGS_PS += $(FAST_FLOAT)

# the copies' sums as lamina's own (LAMINA_FLAGS): the same bytes
$(OBJ_DIR)/grid_copies$(OBJ_EXT) $(OBJ_DIR)/grid_copies_l$(OBJ_EXT): COMPILE_FLAGS += -ffp-contract=off
$(OBJ_DIR_PS)/grid_copies$(OBJ_EXT): COMPILE_FLAGS_PS += -ffp-contract=off

# c-blosc (BLOSC, above): its flag for the snapshot reader only; the stamp, named by the mode, rebuilds it on a toggle
$(OBJ_DIR)/input_output$(OBJ_EXT) $(OBJ_DIR)/input_output_l$(OBJ_EXT) $(OBJ_DIR_PS)/input_output$(OBJ_EXT): DTFE_INC += $(BLOSC_FLAGS)
$(OBJ_DIR)/input_output$(OBJ_EXT) $(OBJ_DIR)/input_output_l$(OBJ_EXT): $(OBJ_DIR)/.blosc_$(HAVE_BLOSC)
$(OBJ_DIR_PS)/input_output$(OBJ_EXT): $(OBJ_DIR_PS)/.blosc_$(HAVE_BLOSC)
%/.blosc_$(HAVE_BLOSC):
	@$(MKDIR_P) $(@D) && rm -f $(@D)/.blosc_* && touch $@

# kdtree2 keeps flags of its own (-ffast-math, none of the project's defines); one object per build
$(OBJ_DIR)/kdtree2$(OBJ_EXT) $(OBJ_DIR_PS)/kdtree2$(OBJ_EXT) $(OBJ_DIR)/kdtree2_l$(OBJ_EXT): $(SRC)/kdtree/kdtree2.hpp $(SRC)/kdtree/kdtree2.cpp Makefile
	$(CC) -O3 -ffast-math -fomit-frame-pointer $(PIC) -Wno-deprecated-declarations -MMD -MP $(MACOS_ISYSROOT) $(WIN_DEFS) $(DTFE_INC) -o $@ -c $(SRC)/kdtree/kdtree2.cpp

# Windows only: the POSIX shims and the manifest resource, one pair per object folder (see WIN_DEFS above)
$(OBJ_DIR)/win_compat$(OBJ_EXT) $(OBJ_DIR_PS)/win_compat$(OBJ_EXT): $(SRC)/win_compat.cc $(SRC)/posix_compat.h Makefile
	@$(MKDIR_P) $(dir $@)
	$(CC) -O2 -std=c++17 -Wall $(WIN_DEFS) -MMD -MP -o $@ -c $(SRC)/win_compat.cc
$(OBJ_DIR)/lamina_res$(OBJ_EXT) $(OBJ_DIR_PS)/lamina_res$(OBJ_EXT): $(SRC)/win/lamina.rc $(SRC)/win/lamina.manifest Makefile
	@$(MKDIR_P) $(dir $@)
	$(WIN_RES) -I $(SRC)/win -O coff -o $@ $(SRC)/win/lamina.rc

# vendored r3d (third_party/r3d, plain C99): exact tetrahedron-cell intersection moments for --exact. One object
# per dir; -fPIC so the o/ object also links into libDTFE. -x c: $(CC) is a C++ driver.
R3D_SRC = third_party/r3d/r3d.c
R3D_FLAGS = -x c -std=c99 -O3 $(if $(filter windows,$(PLATFORM)),,-fPIC) -fomit-frame-pointer -MMD -MP $(MACOS_ISYSROOT)

$(OBJ_DIR)/r3d$(OBJ_EXT) $(OBJ_DIR_PS)/r3d$(OBJ_EXT): $(R3D_SRC) third_party/r3d/r3d.h third_party/r3d/r3d-config.h Makefile
	$(CC) $(R3D_FLAGS) -o $@ -c $(R3D_SRC)

# The Metal GPU deposit hosts (METAL=1 only) embed their kernel source through a generated header, so the binary
# needs no runtime file lookup. $(call embed_kernel,DIR,NAME,ARRAY,PIECES) writes DIR/NAME_msl.h: the PIECES,
# concatenated in this order, as the string ARRAY (shared helpers and parameter headers first, then the kernels).
define embed_kernel
$(1)/$(2)_msl.h: $(4) Makefile
	@$$(MKDIR_P) $(1)
	{ printf 'static const char $(3)[] = R"MSL(\n'; cat $(4); printf '\n)MSL";\n'; } > $$@.tmp
	mv $$@.tmp $$@
endef
$(eval $(call embed_kernel,$(OBJ_DIR_PS),ps_deposit,PS_DEPOSIT_MSL,metal/exact_clip.metal.inc metal/fixed_words.metal.inc $(SRC)/CGAL_triangulation/ps_kernel_params.h metal/ps_common.metal.inc metal/ps_deposit.metal))
$(eval $(call embed_kernel,$(OBJ_DIR),dtfe_deposit,DTFE_DEPOSIT_MSL,metal/exact_clip.metal.inc metal/fixed_words.metal.inc $(SRC)/CGAL_triangulation/dtfe_deposit_params.h metal/dtfe_deposit.metal))

$(OBJ_DIR_PS)/ps_metal_host$(OBJ_EXT): $(SRC)/CGAL_triangulation/ps_metal_host.cc $(SRC)/CGAL_triangulation/gpu_host.h $(SRC)/CGAL_triangulation/gpu_metal_retry.h $(SRC)/CGAL_triangulation/ps_deposit_params.h $(SRC)/CGAL_triangulation/ps_kernel_params.h $(SRC)/fixed_units.h $(OBJ_DIR_PS)/ps_deposit_msl.h Makefile
	$(CC) $(COMPILE_FLAGS_PS) -isystem third_party/metal-cpp -I $(OBJ_DIR_PS) -o $@ -c $(SRC)/CGAL_triangulation/ps_metal_host.cc

# the standard host: one object for the programs, one (*_l) for the library
$(OBJ_DIR)/dtfe_metal_host$(OBJ_EXT) $(OBJ_DIR)/dtfe_metal_host_l$(OBJ_EXT): $(SRC)/CGAL_triangulation/dtfe_metal_host.cc $(SRC)/CGAL_triangulation/gpu_host.h $(SRC)/CGAL_triangulation/gpu_metal_retry.h $(SRC)/CGAL_triangulation/dtfe_gpu_fixed.h $(SRC)/CGAL_triangulation/ps_deposit_params.h $(SRC)/CGAL_triangulation/dtfe_deposit_params.h $(OBJ_DIR)/dtfe_deposit_msl.h Makefile
	$(CC) $(COMPILE_FLAGS) $(PIC) -isystem third_party/metal-cpp -I $(OBJ_DIR) -o $@ -c $(SRC)/CGAL_triangulation/dtfe_metal_host.cc

############################# The programs and the library ##################################
# DOUBLE=1 and DIM=2 name their pairs by BIN_SUFFIX.
# The mode check must FINISH before any object/header rule starts: under -j its wipe would run concurrently with
# sibling prerequisites and delete files mid-recipe. The recursive $(MAKE) starts only after the check's recipe.
DTFE: dtfe_gpu_mode_check
	@$(MAKE) DTFE-build

PS-DTFE: ps_gpu_mode_check
	@$(MAKE) PS-DTFE-build

# $(call program_rule,NAME,DIR,FLAGS,MKDIR,GPU-OBJECTS,TBB-LIBRARIES): NAME-build compiles build_info and links
# $(BIN_DIR)/NAME$(BIN_SUFFIX) from DIR's objects
define program_rule
$(1)-build: $(4) $(call objs,$(2),$(PROGRAM_HEAD) $(PROGRAM_TAIL)) $(5) Makefile
	$$(CC) $$($(3)) $$(BUILD_INFO_FLAGS) -o $(2)/build_info$(OBJ_EXT) -c $(SRC)/build_info.cc
	$$(CC) $$($(3)) $(call objs,$(2),$(PROGRAM_HEAD) build_info $(PROGRAM_TAIL)) $(5) $$(DTFE_LIB) $$(GPU_LIBS) $(6) -o $(BIN_DIR)/$(1)$$(BIN_SUFFIX)$(EXE_EXT)
endef
$(eval $(call program_rule,DTFE,$(OBJ_DIR),COMPILE_FLAGS,set_directories,$(DTFE_GPU_OBJS),$(STD_TBB_LIBS)))
$(eval $(call program_rule,PS-DTFE,$(OBJ_DIR_PS),COMPILE_FLAGS_PS,set_directories_ps,$(PS_GPU_OBJS),$(PS_TBB_LIBS)))

# the shared library libDTFE: the same wipe-vs-build serialization (it shares $(OBJ_DIR))
library: dtfe_gpu_mode_check
	@$(MAKE) library-build

library-build: set_directories set_directories_2 copy_headers $(LIBRARY_OBJS) $(DTFE_GPU_L_OBJS) Makefile
	$(CC) $(COMPILE_FLAGS) -shared $(LIBRARY_OBJS) $(DTFE_GPU_L_OBJS) $(DTFE_LIB) $(GPU_LIBS) $(STD_TBB_LIBS) -o $(LIB_DIR)/libDTFE$(SHARED_EXT)


############################# lamina: voids and each field's extrema of any output (src/analysis) ######################
# C++20, separate from the DTFE objects. -ffp-contract=off with every compiler: the smoothing and the sums keep
# numpy/scipy's own rounding, so 'lamina voids --python' rebuilds the Python pipeline's catalogues.
LAMINA_OBJ_DIR = ./o_lamina
LAMINA_NAMES = lamina_main run_times voids extrema spectral smooth3d spectrum3d catalogue_io grid_input json_impl util fieldset pointstack tool_coarse copy_kernels bricks tool_bricks disk_plan run_plan manifest tool_manifest tool_field_table tool_columns tool_plane h5util tool_merge tool_demo tool_meanfield tool_meanfield_write tool_compare tool_stack query_client proc npstats void_stats void_source table_io tool_profiles tool_environment theory tool_population tool_shapes tool_fieldstats tool_skeleton tool_pointmaps tool_redshifts figstats tool_convergence tool_fate watershed tool_basins tool_voidtree void_tables void_bodies slice_marks void_targets phase_line tool_fields tool_correlation tool_phivoids tool_veldiv tool_spectrum tool_shear sublink groupcat tool_track tool_halos halocat tool_voidhalos halo_env halo_branches splashback tool_haloassembly tool_phasehalos tool_tidaltorque tool_satellites tool_slices tool_export tool_run runlog machine jobs jobs_up_to_date jobs_pipeline jobs_custom jobs_data jobs_plot tool_runs tool_runs_grids tool_job critical tool_critical jobrun jobqueue sim_jobs launcher_text jobs_find jobs_setup run_layout explore_data explore_view explore_slice explore_voids explore_contours explore_flow explore_zoom explore_server explore_hires explore_nested view3d volume3d caustic_skeleton tool_skeleton_mesh scene3d presets3d tool_view3d tess_cache tool_explore preset_needs tool_tables tool_twin tool_box_set box_set_pairs set_model expansion twin_match twin_pm pm_force batch_fft derived_cube line_sums half_smooth block_reader particle_rows fof tool_antihalos tool_streams tool_stream_velocities nearest_grid tool_foldclass void_shares sheet_count tool_multistream quijote tool_quijote treepm treepm_gpu treepm_gpu_tree treepm_run zoom_ics halo_so point_env tool_zoom nexus_scales nexus tool_nexus tng_columns tool_tngfields $(LAMINA_SWEEP)
# (DTFE's sweep over the whole box, for the values at the particles: lamina tng-fields)
LAMINA_SWEEP = std_sweep mesh_deposit flat_delaunay flat_predicates
LAMINA_OBJS = $(addprefix $(LAMINA_OBJ_DIR)/,$(addsuffix $(OBJ_EXT),$(LAMINA_NAMES)))
LAMINA_OPENMP = $(if $(filter macos,$(PLATFORM)),-fopenmp=libomp,-fopenmp)
LAMINA_FLAGS = $(if $(filter debug,$(BUILD_MODE)),-O0 -g3,-O3 -DNDEBUG) -std=c++20 $(LAMINA_OPENMP) -ffp-contract=off \
               -Wall -Wno-sign-compare -MMD -MP $(ARCH_FLAGS) $(DEBUG_FLAGS) $(EXTRA_FLAGS) $(MACOS_ISYSROOT) $(WIN_DEFS)
# (Boost.JSON from 1.87 formats numbers with Boost.Charconv, a library of its own: MSYS2's Boost)
BOOST_CHARCONV = $(if $(filter windows,$(PLATFORM)),$(if $(wildcard $(BOOST_PATH)/lib/libboost_charconv$(BOOST_SFX).*),-lboost_charconv$(BOOST_SFX)))
LAMINA_LIBS = $(LIBRARIES) -lhdf5 $(filter -lmpi,$(HDF5_LIBS)) $(BLOSC_LIBS) -lboost_program_options$(BOOST_SFX) $(BOOST_CHARCONV) $(filter -lfftw3f_threads,$(FFTW_THREADS_LIBS)) -lfftw3f $(filter -lfftw3_threads,$(FFTW_THREADS_LIBS)) -lfftw3 -lgsl -lgslcblas -lgmp -lmpfr -lz -lm
# Windows: lamina and lamina-app link the POSIX shims and the manifest too
LAMINA_WIN_OBJS = $(if $(filter windows,$(PLATFORM)),$(LAMINA_OBJ_DIR)/win_compat$(OBJ_EXT) $(LAMINA_OBJ_DIR)/lamina_res$(OBJ_EXT))
LAMINA_LIBS += $(WIN_LIBS)

# (the binary is ./lamina, so the target is the file itself, not a phony name beside it)
lamina$(EXE_EXT): $(LAMINA_OBJS) $(LAMINA_WIN_OBJS)
	$(CC) $(LAMINA_FLAGS) $(BUILD_INFO_FLAGS) -c $(SRC)/build_info.cc -o $(LAMINA_OBJ_DIR)/build_info$(OBJ_EXT)
	$(CC) $(LAMINA_FLAGS) $(LAMINA_OBJS) $(LAMINA_OBJ_DIR)/build_info$(OBJ_EXT) $(LAMINA_WIN_OBJS) $(LAMINA_LIBS) -o $@

$(LAMINA_OBJ_DIR)/%$(OBJ_EXT): $(SRC)/analysis/%.cc Makefile | $(LAMINA_OBJ_DIR)
	$(CC) $(LAMINA_FLAGS) $(INCLUDES) -c $< -o $@

# the sweep's objects with DTFE's own flags: CGAL's rounding for the exact predicates, FAST_FLOAT for the rest
LAMINA_SWEEP_FLAGS = $(if $(filter debug,$(BUILD_MODE)),-O0 -g3,-O3 -DNDEBUG) -std=c++17 -DOPEN_MP $(LAMINA_OPENMP) -Wno-psabi -Wno-cpp -Wno-deprecated-declarations \
                     -frounding-math -MMD -MP $(ARCH_FLAGS) $(DEBUG_FLAGS) $(EXTRA_FLAGS) $(MACOS_ISYSROOT) $(WIN_DEFS)
$(addprefix $(LAMINA_OBJ_DIR)/,$(addsuffix $(OBJ_EXT),$(LAMINA_SWEEP))): $(LAMINA_OBJ_DIR)/%$(OBJ_EXT): $(SRC)/CGAL_triangulation/%.cc Makefile | $(LAMINA_OBJ_DIR)
	$(CC) $(LAMINA_SWEEP_FLAGS) $(if $(filter flat_predicates,$*),,$(FAST_FLOAT)) $(INCLUDES) -c $< -o $@

# (h5util alone opens snapshots: c-blosc's flag and its stamp, as input_output's above)
$(LAMINA_OBJ_DIR)/h5util$(OBJ_EXT): INCLUDES += $(BLOSC_FLAGS)
$(LAMINA_OBJ_DIR)/h5util$(OBJ_EXT): $(LAMINA_OBJ_DIR)/.blosc_$(HAVE_BLOSC)
# the tree solver's force sums: fused multiply-adds and vectorised square roots (its results are checked against an
# exact sum, not bit by bit)
$(LAMINA_OBJ_DIR)/treepm$(OBJ_EXT): LAMINA_FLAGS += -ffp-contract=fast -fno-math-errno -fno-trapping-math
# its GPU (Metal on Apple silicon; a machine without gets an object that says so), the kernels embedded as the deposits'
ifeq ($(PLATFORM)-$(ARCH),macos-arm64)
ifneq ($(wildcard third_party/metal-cpp/Metal/Metal.hpp),)
$(eval $(call embed_kernel,$(LAMINA_OBJ_DIR),treepm,TREEPM_MSL,$(SRC)/analysis/treepm_gpu_params.h metal/treepm.metal))
$(LAMINA_OBJ_DIR)/treepm_gpu$(OBJ_EXT): $(LAMINA_OBJ_DIR)/treepm_msl.h
$(LAMINA_OBJ_DIR)/treepm_gpu$(OBJ_EXT): LAMINA_FLAGS += -DLAMINA_METAL -isystem third_party/metal-cpp -I $(LAMINA_OBJ_DIR)
LAMINA_LIBS += -framework Metal -framework Foundation
endif
endif
# the particle-mesh force and its transforms: fused multiply-adds where the CPU has them (nothing there copies NumPy's rounding)
$(LAMINA_OBJ_DIR)/pm_force$(OBJ_EXT) $(LAMINA_OBJ_DIR)/batch_fft$(OBJ_EXT) $(LAMINA_OBJ_DIR)/line_sums$(OBJ_EXT): LAMINA_FLAGS += -ffp-contract=fast
# the NEXUS+ signatures: these too, and square roots without errno (Windows: 16-byte registers, see FAST_FLOAT)
$(LAMINA_OBJ_DIR)/nexus_scales$(OBJ_EXT): LAMINA_FLAGS += -ffp-contract=fast -fno-math-errno -fno-trapping-math $(if $(filter windows,$(PLATFORM)),-mno-avx)
# the density's environment at points: double sums rounded to float32, or checked against the transforms
$(LAMINA_OBJ_DIR)/point_env$(OBJ_EXT): LAMINA_FLAGS += -ffp-contract=fast

$(LAMINA_OBJ_DIR):
	@mkdir -p $@

# (Windows only) the shims and the manifest for lamina and lamina-app
$(LAMINA_OBJ_DIR)/win_compat$(OBJ_EXT): $(SRC)/win_compat.cc $(SRC)/posix_compat.h Makefile | $(LAMINA_OBJ_DIR)
	$(CC) -O2 -std=c++17 -Wall $(WIN_DEFS) -MMD -MP -o $@ -c $(SRC)/win_compat.cc
$(LAMINA_OBJ_DIR)/lamina_res$(OBJ_EXT): $(SRC)/win/lamina.rc $(SRC)/win/lamina.manifest Makefile | $(LAMINA_OBJ_DIR)
	$(WIN_RES) -I $(SRC)/win -O coff -o $@ $(SRC)/win/lamina.rc

-include $(wildcard $(LAMINA_OBJ_DIR)/*.d)

############################# lamina-app: the desktop app (Qt 6 Widgets, C++; src/app) ################################
# Built on lamina's library objects. Qt comes from pkg-config (Homebrew: brew install qt; Debian/Ubuntu:
# qt6-base-dev). No moc: the app's classes use lambdas and plain callbacks, not Qt's signal macros.
APP_OBJ_DIR = ./o_app
APP_NAMES = app_main app_icon runs_tab running_tab run_panel widgets widget_dump job_tabs job_tabs_build job_tabs_specs job_tabs_advanced job_tabs_check job_tabs_plan job_lists shown_job run_logs looks figures_tab figure_export setup_dialog stroke_fill stroke_check explore_canvas vector_arrows explore_tab overlay_search explore_voids_ui explore_critical_ui explore_flow_ui explore_grid_ui explore_nested_ui explore_runs explore_save figure_draw explore_zoom_ui explore_server_ui explore_answer_ui volume_rhi scene_rhi volume_check gpu_sums view3d_draw view3d_painter view3d_ui explore_3d_ui view_line explore_steps explore_tables explore_missing explore_presets_ui explore_preset_overlays explore_preset_maps explore_preset_zooms explore_preset_phase phase_chart explore_preset_grids explore_preset_pages wrap_row sim_window twin_dialog quijote_dialog zoom_dialog plots_tab quiet_work
APP_LAMINA = runlog run_times machine jobs jobs_up_to_date jobs_pipeline jobs_custom jobs_data jobs_plot jobrun jobqueue sim_jobs launcher_text jobs_find jobs_setup run_plan tng_columns h5util util proc json_impl run_layout explore_data explore_view explore_slice batch_fft derived_cube line_sums half_smooth block_reader particle_rows explore_contours explore_voids explore_flow explore_zoom explore_server explore_hires explore_nested view3d volume3d caustic_skeleton scene3d presets3d void_tables preset_needs void_bodies slice_marks void_targets phase_line table_io smooth3d halocat groupcat sublink tool_meanfield spectral tess_cache query_client fieldset manifest npstats pointstack copy_kernels bricks expansion twin_match set_model quijote
APP_OBJS = $(addprefix $(APP_OBJ_DIR)/,$(addsuffix $(OBJ_EXT),$(APP_NAMES)))
QT_PKG = Qt6Widgets
QT_PKG_CONFIG = pkg-config
ifeq ($(PLATFORM),macos)
    # Homebrew's Qt, whichever pkg-config comes first on PATH (MacPorts' searches only /opt/local)
    QT_PKG_CONFIG = PKG_CONFIG_PATH="$(BREW_PREFIX)/opt/qt/lib/pkgconfig:$(BREW_PREFIX)/lib/pkgconfig:$$PKG_CONFIG_PATH" pkg-config
endif
# The 3D view's GPU ray-march (src/app/volume_rhi.cc) uses Qt's RHI: its headers sit in QtGui's versioned folder
# (QtGui/<version>/QtGui/rhi, CMake's Qt6::GuiPrivate) and the shaders are compiled at start by Qt Shader Tools. A Qt
# without them (before 6.6, or no qtshadertools) builds the app with the CPU's ray-march only (said once by make).
QT_VER := $(shell $(QT_PKG_CONFIG) --modversion Qt6Gui 2>/dev/null)
QT_INC_DIRS := $(patsubst -I%,%,$(filter -I%,$(shell $(QT_PKG_CONFIG) --cflags Qt6Gui Qt6ShaderTools 2>/dev/null)))
# (an include folder, or a macOS framework's -I folder whose headers sit under Headers/)
QT_RHI_DIR := $(firstword $(foreach d,$(QT_INC_DIRS),$(foreach h,$(d) $(d)/Headers,$(if $(wildcard $(h)/$(QT_VER)/QtGui/rhi/qrhi.h),$(h)/$(QT_VER)/QtGui))))
QT_BAKER_DIR := $(firstword $(foreach d,$(QT_INC_DIRS),$(foreach h,$(d) $(d)/Headers,$(if $(wildcard $(h)/$(QT_VER)/QtShaderTools/rhi/qshaderbaker.h),$(h)/$(QT_VER)/QtShaderTools))))
ifneq ($(and $(QT_RHI_DIR),$(QT_BAKER_DIR)),)
    QT_PKG += Qt6ShaderTools
    QT_RHI_FLAGS = -I$(QT_RHI_DIR) -I$(QT_BAKER_DIR)
else
    QT_RHI_FLAGS = -DLAMINA_NO_RHI
    ifneq ($(QT_VER),)
        ifneq ($(filter lamina-app,$(MAKECMDGOALS)),)
            $(warning Qt $(QT_VER): no QtGui/$(QT_VER)/QtGui/rhi or QtShaderTools headers found: lamina-app draws 3D volumes on the CPU only)
        endif
    endif
endif
# Explore's native figure save (src/app/figure_draw.cc) writes .svg with Qt SVG when it is there (Homebrew's qt has it;
# Debian/Ubuntu: qt6-svg-dev); without it an .svg save goes to the Python drawer as before.
ifneq ($(shell $(QT_PKG_CONFIG) --exists Qt6Svg 2>/dev/null && echo yes),)
    QT_PKG += Qt6Svg
    QT_SVG_FLAGS = -DLAMINA_HAVE_QTSVG
endif
QT_CFLAGS = $(shell $(QT_PKG_CONFIG) --cflags $(QT_PKG) 2>/dev/null) $(QT_RHI_FLAGS) $(QT_SVG_FLAGS)
QT_LIBS_PKG = $(shell $(QT_PKG_CONFIG) --libs $(QT_PKG) 2>/dev/null)
QT_LIBS = $(QT_LIBS_PKG)
ifeq ($(PLATFORM),linux)
    # a Qt outside the system's library folders (conda, a Qt installer): found at run time without LD_LIBRARY_PATH
    comma := ,
    QT_LIBS = $(QT_LIBS_PKG) $(patsubst -L%,-Wl$(comma)-rpath$(comma)%,$(filter -L%,$(QT_LIBS_PKG)))
endif

lamina-app$(EXE_EXT): $(APP_OBJS) $(addprefix $(LAMINA_OBJ_DIR)/,$(addsuffix $(OBJ_EXT),$(APP_LAMINA))) $(LAMINA_WIN_OBJS)
	@[ -n "$(QT_LIBS)" ] || { echo ">> lamina-app needs Qt 6 (pkg-config $(QT_PKG)): brew install qt / apt install qt6-base-dev"; exit 1; }
	$(CC) $(LAMINA_FLAGS) $(BUILD_INFO_FLAGS) -c $(SRC)/build_info.cc -o $(APP_OBJ_DIR)/build_info$(OBJ_EXT)
	$(CC) $(LAMINA_FLAGS) $^ $(APP_OBJ_DIR)/build_info$(OBJ_EXT) $(QT_LIBS) $(LAMINA_LIBS) $(if $(filter windows,$(PLATFORM)),-mwindows) -o $@

$(APP_OBJ_DIR)/%$(OBJ_EXT): $(SRC)/app/%.cc Makefile | $(APP_OBJ_DIR)
	@[ -n "$(QT_CFLAGS)" ] || { echo ">> lamina-app needs Qt 6 (pkg-config $(QT_PKG)): brew install qt / apt install qt6-base-dev"; exit 1; }
	$(CC) $(LAMINA_FLAGS) $(if $(filter windows,$(PLATFORM)),,-fPIC) $(QT_CFLAGS) $(INCLUDES) -c $< -o $@

$(APP_OBJ_DIR):
	@mkdir -p $@

# on Windows 'make lamina lamina-app' builds lamina.exe and lamina-app.exe
ifeq ($(PLATFORM),windows)
.PHONY: lamina lamina-app
lamina: lamina.exe
lamina-app: lamina-app.exe
endif

-include $(wildcard $(APP_OBJ_DIR)/*.d)

clean:
	$(RM_RF) $(BIN_DIR)/DTFE$(EXE_EXT) $(BIN_DIR)/PS-DTFE$(EXE_EXT) $(BIN_DIR)/DTFE-double$(EXE_EXT) $(BIN_DIR)/PS-DTFE-double$(EXE_EXT) $(BIN_DIR)/DTFE-2d*$(EXE_EXT) $(BIN_DIR)/PS-DTFE-2d*$(EXE_EXT) ./o_2d*/*$(OBJ_EXT) ./o_ps_2d*/*$(OBJ_EXT) ./o_2d*/*.d ./o_ps_2d*/*.d ./o/*$(OBJ_EXT) ./o_ps/*$(OBJ_EXT) ./o/*.d ./o_ps/*.d ./o_d/*$(OBJ_EXT) ./o_ps_d/*$(OBJ_EXT) ./o_d/*.d ./o_ps_d/*.d $(LIB_DIR)/*DTFE$(SHARED_EXT) $(BIN_DIR)/lamina$(EXE_EXT) $(LAMINA_OBJ_DIR)/*$(OBJ_EXT) $(LAMINA_OBJ_DIR)/*.d $(BIN_DIR)/lamina-app$(EXE_EXT) $(APP_OBJ_DIR)/*$(OBJ_EXT) $(APP_OBJ_DIR)/*.d

# ---- make check: a quick test of the built 3D pair, ./DTFE and ./PS-DTFE, with no simulation data. It builds nothing
# (a plain 'make DTFE' could change the build mode and wipe a METAL=1 build). Runs tests/run_tests.py,
# tests/dtfe_mc_average_check.sh and tests/ps_smoke_test.sh with the python that scripts/h5py_python.sh finds.
.PHONY: check
check:
	@for b in DTFE PS-DTFE; do [ -x ./$$b ] || { echo ">> make check: ./$$b is not built (make DTFE PS-DTFE)"; exit 1; }; done
	@. scripts/h5py_python.sh && env -u LAMINA_TEST_REFERENCE_DIR -u LAMINA_TEST_PRECISION "$$(h5py_python)" tests/run_tests.py
	@env -u LAMINA_TEST_PRECISION tests/dtfe_mc_average_check.sh --no-build
	@env -u LAMINA_TEST_PRECISION tests/ps_smoke_test.sh --no-build
	@echo ">> make check PASSED: tests/run_tests.py, tests/dtfe_mc_average_check.sh, tests/ps_smoke_test.sh"

# ---- deps-check: verify the required headers/libraries exist before a long compile dies with a cryptic error,
# and print the per-platform install command. Each spec is header:name:brew-package:apt-package; the header is
# searched in every -I directory this Makefile will pass to the compiler.
DEPS_SPECS = \
	gsl/gsl_math.h:GSL:gsl:libgsl-dev \
	boost/program_options.hpp:Boost:boost:libboost-all-dev \
	CGAL/version.h:CGAL:cgal:libcgal-dev \
	gmp.h:GMP:gmp:libgmp-dev \
	mpfr.h:MPFR:mpfr:libmpfr-dev \
	H5Cpp.h:HDF5-C++:hdf5:libhdf5-dev \
	fftw3.h:FFTW3:fftw:libfftw3-dev

.PHONY: deps-check
deps-check:
	@echo ">> checking build dependencies (compiler: $(CC))"
	@command -v $(firstword $(CC)) >/dev/null 2>&1 \
		|| { echo "  MISSING  C++ compiler '$(CC)' (macOS: xcode-select --install && brew install llvm libomp; Linux: install g++)"; exit 1; }
	@missing_brew=""; missing_apt=""; fail=0; \
	incdirs="$(subst -I ,,$(INCLUDES)) $(if $(filter windows,$(PLATFORM)),$(WIN_PREFIX)/include) /usr/include /usr/local/include /usr/include/*-linux-gnu"; \
	for spec in $(DEPS_SPECS); do \
		hdr=$$(echo "$$spec" | cut -d':' -f1); \
		name=$$(echo "$$spec" | cut -d':' -f2); \
		brewpkg=$$(echo "$$spec" | cut -d':' -f3); \
		aptpkg=$$(echo "$$spec" | cut -d':' -f4); \
		found=""; \
		for inc in $$incdirs; do \
			if [ -e "$$inc/$$hdr" ]; then found="$$inc/$$hdr"; break; fi; \
		done; \
		if [ -n "$$found" ]; then \
			printf '   OK       %-12s %s\n' "$$name" "$$found"; \
		else \
			printf '   MISSING  %-12s (header %s not found on the include path)\n' "$$name" "$$hdr"; \
			fail=1; missing_brew="$$missing_brew $$brewpkg"; missing_apt="$$missing_apt $$aptpkg"; \
		fi; \
	done; \
	if [ -e "$(LIBDEFLATE_PATH)/include/libdeflate.h" ]; then \
		printf '   OK       %-12s %s (optional: the tessellation cache codec)\n' "libdeflate" "$(LIBDEFLATE_PATH)/include/libdeflate.h"; \
	else \
		printf '   optional %-12s not found: the tessellation cache uses zlib (brew install libdeflate / apt-get install libdeflate-dev)\n' "libdeflate"; \
	fi; \
	if [ "$(HAVE_BLOSC)" = 1 ]; then \
		printf '   OK       %-12s %s (optional: Blosc-compressed snapshots, Quijote and CAMELS)\n' "c-blosc" "$(BLOSC_PATH)/include/blosc.h"; \
	else \
		printf '   optional %-12s not found: Quijote and CAMELS snapshots need HDF5 plug-ins without it (brew install c-blosc / apt-get install libblosc-dev)\n' "c-blosc"; \
	fi; \
	if [ "$$fail" -eq 1 ]; then \
		echo ""; \
		echo ">> missing dependencies -- install them with:"; \
		echo "   macOS (Homebrew):  brew install$$missing_brew"; \
		echo "   Ubuntu/Debian:     sudo apt-get install$$missing_apt"; \
		echo "   Fedora/RHEL:       see docs/building.md"; \
		exit 1; \
	fi; \
	echo ">> all build dependencies found"

# Platform detection test (useful for debugging)
test-platform:
	@echo "Detected platform: $(PLATFORM)"
	@echo "Operating system: $(UNAME_S)"
	@echo "Architecture: $(shell uname -m)"
ifeq ($(PLATFORM),macos)
	@echo "Homebrew prefix: $(BREW_PREFIX)"
endif
	@echo "Build mode: $(BUILD_MODE)"
	@echo "Compiler: $(CC)"
	@echo "Executable extension: '$(EXE_EXT)'"
	@echo "Shared library extension: '$(SHARED_EXT)'"
	@echo "Object file extension: '$(OBJ_EXT)'"
	@echo "GSL path: $(GSL_PATH)"
	@echo "Boost path: $(BOOST_PATH)"
	@echo "CGAL path: $(CGAL_PATH)"
	@echo "Compile flags: $(COMPILE_FLAGS)"
	@echo "Include flags: $(INCLUDES)"
	@echo "Libraries: $(DTFE_LIB)"

# the folders are made here too: under 'make -j' this rule can run before set_directories_2
copy_headers:
	@$(MKDIR_P) $(INC_DIR)/CGAL_triangulation
	cp $(addprefix $(SRC)/, $(HEADERS_1)) $(INC_DIR)
	cp $(addprefix $(SRC)/, $(HEADERS_2)) $(INC_DIR)/CGAL_triangulation

set_directories:
	@$(MKDIR_P) $(OBJ_DIR)
	@$(MKDIR_P) $(BIN_DIR)

set_directories_ps:
	@$(MKDIR_P) $(OBJ_DIR_PS)

set_directories_2:
	@$(MKDIR_P) $(LIB_DIR)
	@$(MKDIR_P) $(INC_DIR)
	@$(MKDIR_P) $(INC_DIR)/CGAL_triangulation

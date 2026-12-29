/* The coarse copies and the fast-read copies of a run's grids ('--coarse-copies', '--fast-read-copies'), made from the planes while the run
   computes them (output_planes.h) or from the grids in memory (writeOutputData), so that nobody reads the files again for them. The bytes and
   the records are those of 'lamina coarse' and 'lamina bricks' (analysis/tools/tool_coarse.cc, analysis/grids/bricks.h). No DTFE types here.

   The copies are written as '<copy>.unfinished.<pid>' and put in place after the grids are (place()): a copy never lies beside a grid of
   another run that a record vouches for. Their records then go into 'coarse<L>/<prefix>.coarse.json' and 'bricks/<prefix>.bricks.json', which
   lamina reads over its manifest's, and moves into it. Whatever goes wrong with the copies leaves the run and its grids alone; and where the
   disk fills up before the run's own files are written, the copies go and give them their room (tryAgain()). */

#ifndef GRID_COPIES_HEADER
#define GRID_COPIES_HEADER

#include <cerrno>
#include <cstddef>
#include <functional>
#include <ios>
#include <memory>
#include <string>
#include <vector>

namespace gridCopies
{

struct Want
{
    std::vector<int> levels;              // the coarse copies' cells a side
    int fastRead = 0;                     // 0 none, 1 of the density and the velocity, 2 of every grid
    double keepFree = 0.;                 // no fast-read copies where they would leave less than these bytes of the disk free
    bool any() const { return fastRead != 0 or not levels.empty(); }
};

// '--fast-read-copies' by its value; -1 for another word
inline int fastReadOf(std::string const &word) { return word.empty() ? 0 : word == "main" ? 1 : word == "all" ? 2 : -1; }

// what the user's options ask for
template <class Options>
Want wantOf(Options const &u) { Want w; w.levels = u.coarseCopies; w.fastRead = fastReadOf( u.fastReadCopies ); w.keepFree = 1e9 * u.keepFreeGb; return w; }

// A grid file of the run: '<output>.<suffix>'
struct Grid
{
    std::string suffix;                   // ('a_den')
    size_t values = 1;                    // a cell's
};

// whether the field table knows the grid file (what is no grid has no copies: the per-stream records, the points)
bool isGrid(std::string const &suffix);

// The most memory that the copies of these grids of n^3 cells take while 'threads' threads hand in planes, and the least that is of any use
struct Memory { double most = 0., least = 0.; };
Memory memory(size_t n, size_t valueBytes, std::vector<Grid> const &grids, Want const &want, int threads);

class Maker
{
public:
    ~Maker();
    // 'grids': every grid file that the run writes, in any order; 'others': the bytes of the files that it writes after them;
    // 'room': the memory that the copies may take. Null where there are none to make: no level that divides n, or no room on the disk beside
    // the run's files. 'said': what is left out, a sentence for the run log
    static std::unique_ptr<Maker> make(std::string const &output, size_t n, size_t valueBytes, std::vector<Grid> const &grids, double others,
                                       Want const &want, double room, int threads, std::string &said);

    // cells [from, from + cells) of x-plane 'plane' of a grid, any order of planes, from any thread
    void cells(std::string const &suffix, size_t plane, size_t from, size_t cells, void const *data);
    // the plane was changed in its file since
    void changed(size_t plane);
    // this grid is not written after all
    void leaveOut(std::string const &suffix);
    // the planes are all in: what they did not give (no memory, changed since) is made from the files. read(suffix, plane, planes, to)
    typedef std::function<bool(std::string const &, size_t, size_t, void *)> Reader;
    void finish(Reader const &read);

    // a whole grid in memory. The density of a pass comes before its velocity, and both before its dispersion, and they stay until then
    void whole(std::string const &suffix, void const *data, size_t bytes);

    // a word for the run log
    std::string summary() const;

    struct Data;
private:
    Maker();
    std::unique_ptr<Data> d;
    friend std::string place(bool good);
};

// The copies wait here for the grids to be in their place ...
void waitForGrids(std::unique_ptr<Maker> maker);
// ... and then ('good') get theirs, and their records, else go. What happened, for the run log ("" for nothing)
std::string place(bool good);

// A write of one of the run's own files has failed with the error 'why': whether to try it again, the 'tries'-th time. Only on a full disk
// while copies are in the making: these are given up. A few tries more come after some waiting: file systems (APFS, ext4) take their time
// to free what a deleted file held. From any thread
bool tryAgain(int why, int &tries);
// whether a write of the run's own is to fail so, for the tests: from the LAMINA_TEST_DISK_FULL-th on, as long as there are copies in the making
bool fullInTest();

// The bytes of the open stream 'file' of 'path' by write(), which writes all of them: from their start again where the disk was full.
// What went wrong in the end is in the stream's state
template <class Stream, class Write>
void write(Stream &file, std::string const &path, std::ios::openmode const mode, Write const &write)
{
    for (int tries = 0; ; )
    {
        errno = 0;
        write();
        file.flush();
        if ( fullInTest() ) { file.setstate( std::ios::badbit ); errno = ENOSPC; }
        if ( file or not tryAgain( errno, tries ) ) return;
        file.close();
        file.clear();
        file.open( path.c_str(), mode | std::ios::out | std::ios::trunc );
    }
}

// deletes the unfinished copies of 'output' whose run is gone
void cleanStale(std::string const &output);

} // namespace gridCopies

#endif

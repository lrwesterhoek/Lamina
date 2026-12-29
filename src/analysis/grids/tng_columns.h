// The columns of TNG's own snapshot files behind 'lamina tng-fields': where each one lies (the merged file, or the chunks as
// they came from TNG's server) and the fields that can be made of them.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace lamina {

// One particle type of one snapshot (0 gas, 1 dark matter). A snapshot's files are one after the other in one order of their
// particles, the merged file too: columns from different places are the columns of the same rows.
class TngColumns {
public:
    // places: snapshot files, or folders with chunks 'snap_NNN.*.hdf5'. The first one with a column is where it is read;
    // a place that lacks chunks, is a part of a snapshot only, or is of another time or number of rows than the first one
    // with positions, is left out (notes).
    // glance: by the first chunk of a folder alone, enough to say what there is (has), not to read it.
    TngColumns(int type, const std::vector<std::string>& places, const std::string& snap, bool glance = false);
    int64_t rows() const { return n_; }                       // 0: no positions anywhere
    bool has(const std::string& column) const;
    std::string place(const std::string& column) const;       // where it is read
    std::vector<std::string> files(const std::string& column) const;      // ... each of them, with rows of this type
    bool uses(const std::string& place) const;                // it has columns, and is not left out
    // it has no ParticleIDs to compare its order with that of the positions
    bool unchecked(const std::string& place) const { return unchecked_.count(place) > 0; }
    bool away() const { return away_; }                       // a place is there but cannot be read (a link to a disk that is off)
    const std::vector<std::string>& notes() const { return notes_; }
    double scale_factor() const { return a_; }
    double box_mpc() const { return box_; }                   // comoving

    // rows lo .. lo + n, every component, comoving and without h: kpc, 1e10 Msun, 1e10 Msun/kpc^3, km/s. The rest as TNG
    // gives it: the potential in (km/s)^2 / a, the magnetic field in units of 2.6e-6 G / a^2.
    void read(const std::string& column, int64_t lo, int64_t n, std::vector<double>& out) const;

private:
    struct File {
        std::string path;
        int64_t first = 0, rows = 0;
    };
    struct Place {
        std::string name;
        std::vector<File> files;                              // those with rows of this type
        std::vector<std::string> columns;                     // in every one of them
        int64_t rows = 0;
        double h = 1.;                                        // still in the units (1: taken out)
        double a = 1., box = 0.;                              // Mpc
    };
    const Place* find(const std::string& column) const;
    void look(const std::string& place, const std::string& snap, bool glance);
    void check_order(const Place& a, const Place& b);

    std::string group_;
    std::vector<Place> places_;
    std::vector<std::string> notes_;
    std::set<std::string> unchecked_;
    bool away_ = false;
    int64_t n_ = 0;
    double a_ = 1., box_ = 0.;
};

// The fields, in the table's order (field_table.h: their files, units and labels), and what each is made of
struct TngField {
    const char* name;
    int type;
    std::vector<std::string> columns;                         // beside the positions
    bool full = false;                                        // only TNG's full snapshots have them, not the mini ones
};
const std::vector<TngField>& tng_fields();
// Those that a list names, with spaces or commas between them ("all": every one), in the table's order; throws on an unknown one
std::vector<std::string> tng_fields_of(const std::string& words);
bool tng_full_snapshot(int64_t snapshot);                     // ('download_snapshots.sh --tng-fields' has the same list)
// ... those a snapshot of a run can have (dark: a run without gas)
std::vector<TngField> tng_fields_for(bool dark, int64_t snapshot);
// the first column of the field that is not there ('': all are)
std::string missing_column(const TngField& field, const TngColumns& columns);
// Where the columns of a snapshot may lie: its merged file(s), then 'columns/', 'gas/' and the folder itself
std::vector<std::string> tng_column_places(const std::string& snapdir, const std::vector<std::string>& merged);
// The fields that a 'snapdir_NNN' has the columns for, at a glance
std::vector<std::string> tng_fields_in(const std::string& snapdir, const std::vector<std::string>& merged);

}  // namespace lamina

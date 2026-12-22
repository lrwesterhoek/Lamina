// Export from the Figures tab: copies of chosen figures in another folder, as PNG, PDF or both. A figure saved in both
// formats keeps its own files; one that is an image only becomes a PDF page that holds the image.
#pragma once
#include <string>
#include <vector>

namespace lamina::app {

enum class ExportFormat { png, pdf, both };

struct ExportResult {
    std::vector<std::string> written;    // the files made
    std::vector<std::string> there;      // files that were there already and left alone ('replace' off)
    int images_in_pdf = 0;               // PDFs that hold the image, for want of a PDF of the figure
    int no_png = 0;                      // figures only there as a PDF: exported as that
    std::vector<std::string> failed;
};

// Two files of one save (within two minutes of each other), not a figure and what an older run left under its name.
bool saved_together(const std::string& a, const std::string& b);

// The files of one figure: 'path' itself and the same name in another format beside it, when it was saved with it.
std::vector<std::string> figure_files(const std::string& path);

// 'figures' into 'folder' (made when it is not there), under their own names; those from different folders keep the
// subfolders below what they have in common.
ExportResult export_figures(const std::vector<std::string>& figures, const std::string& folder, ExportFormat format, bool replace);
// One figure into the file 'to'; its ending (.png or .pdf) is the format.
ExportResult export_figure(const std::string& figure, const std::string& to, bool replace);

}  // namespace lamina::app

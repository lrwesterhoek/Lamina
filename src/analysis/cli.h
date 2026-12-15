// The command line of the lamina subcommands, as the Python tools took theirs (dtfelib.cli.new_parser): no option is
// guessed from a prefix, '--name value' and '--name=value' both work, a parse error exits 2 with the subcommand's name.
#pragma once
#include <iostream>
#include <string>

#include <boost/program_options.hpp>

namespace lamina {

namespace po = boost::program_options;

constexpr int kCliStyle = po::command_line_style::default_style & ~po::command_line_style::allow_guessing;

// Parse argv into vm; false (after printing "lamina <name>: <error>" to stderr) on an error.
inline bool cli_parse(const std::string& name, int argc, char** argv, const po::options_description& all,
                      const po::positional_options_description& pos, po::variables_map& vm) {
    try {
        po::store(po::command_line_parser(argc, argv).options(all).positional(pos).style(kCliStyle).run(), vm);
        po::notify(vm);
    } catch (const std::exception& e) {
        std::cerr << "lamina " << name << ": error: " << e.what() << std::endl;
        return false;
    }
    return true;
}

}  // namespace lamina

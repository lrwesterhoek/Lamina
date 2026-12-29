// The command line of the lamina subcommands, as the Python tools took theirs (dtfelib.cli.new_parser): no option is
// guessed from a prefix, '--name value' and '--name=value' both work, a parse error exits 2 with the subcommand's name.
#pragma once
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <boost/program_options.hpp>

namespace lamina {

namespace po = boost::program_options;

constexpr int kCliStyle = po::command_line_style::default_style & ~po::command_line_style::allow_guessing;

// An option whose variable already holds its default: options_json says it. (--help has it in the option's own text, and
// vm.count still tells whether the option was typed: no default_value of Boost's.)
template <class T>
struct Held : po::typed_value<T> {
    T held;
    explicit Held(T& x) : po::typed_value<T>(&x), held(x) {}
};
template <class T>
Held<T>* with_default(T& x) { return new Held<T>(x); }
template <class T>
Held<std::vector<T>>* with_default(std::vector<T>& x) {
    auto* v = new Held<std::vector<T>>(x);
    v->multitoken();
    return v;
}

// The same for an option that is one of a few words; cli_parse refuses another. An empty default: the command chooses.
struct Choice : Held<std::string> {
    std::vector<std::string> words;
    Choice(std::string& x, std::vector<std::string> w) : Held<std::string>(x), words(std::move(w)) {}
};
inline Choice* choice_of(std::string& x, std::vector<std::string> words) { return new Choice(x, std::move(words)); }

// The command's options as JSON, {"command", "options": [{"name", "kind", "default", "choices", "help"}]}: 'lamina <command>
// --options-json' prints it. The scripts of the halo figures take their options from it (dtfelib.lamina.figure_job).
// kind: bool, int, float, text, choice, or ints, floats, texts of several; default: null where only the help says it.
std::string options_json(const std::string& name, const po::options_description& all);

// "--sample must be resolved or deep" for a choice option of 'vm' that holds another word; "" when there is none.
std::string choice_problem(const po::options_description& all, const po::variables_map& vm);

// Parse argv into vm; false (after printing "lamina <name>: <error>" to stderr) on an error.
inline bool cli_parse(const std::string& name, int argc, char** argv, const po::options_description& all,
                      const po::positional_options_description& pos, po::variables_map& vm) {
    if (argc == 2 && std::string(argv[1]) == "--options-json") {
        std::cout << options_json(name, all) << std::endl;
        std::exit(0);
    }
    try {
        po::store(po::command_line_parser(argc, argv).options(all).positional(pos).style(kCliStyle).run(), vm);
        po::notify(vm);
    } catch (const std::exception& e) {
        std::cerr << "lamina " << name << ": error: " << e.what() << std::endl;
        return false;
    }
    const std::string problem = vm.count("help") ? "" : choice_problem(all, vm);
    if (!problem.empty()) std::cerr << "lamina " << name << ": " << problem << std::endl;
    return problem.empty();
}

}  // namespace lamina

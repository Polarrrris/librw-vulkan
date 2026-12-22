// ES 1.00 input for the borrowed PC layout. Preserve whitespace in main so
// precompiled modules and on-disk keys remain usable across renderer switches.
#include "vktranslate.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
using std::string;
struct Decl { string kind, type, name; uint32_t count; };
struct Stage { std::vector<Decl> declarations; string globals, main; };
struct Field { string type, name; uint32_t count, offset; };

bool identifier(char c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

string rewrite(const string &text, bool body, bool fragment)
{
    string result;
    for (size_t i = 0; i < text.size();) {
        if (!identifier(text[i])) {
            result += text[i++];
            continue;
        }
        size_t start = i;
        while (i < text.size() && identifier(text[i])) ++i;
        const string word = text.substr(start, i - start);
        if (word == "lowp" || word == "mediump" || word == "highp") continue;
        if (body && word == "texture2D") result += "texture";
        else if (body && fragment && word == "gl_FragColor") result += "out_FragColor";
        else result += word;
    }
    return result;
}

bool parse(string code, bool fragment, Stage &out)
{
    auto version = code.find("#version");
    if (version != string::npos) {
        const auto end = code.find('\n', version);
        if (end == string::npos) return false;
        code.erase(version, end + 1 - version);
    }
    auto start = code.find("void main");
    if (start == string::npos) return false;
    out.main = rewrite(code.substr(start), true, fragment);
    auto end = out.main.rfind('}');
    if (end == string::npos) return false;
    if (!fragment) out.main.insert(end, "gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;\n");
    std::istringstream header(rewrite(code.substr(0, start), false, fragment));
    string line;
    while (std::getline(header, line, ';')) {
        std::istringstream tokens(line);
        Decl d = {};
        if (!(tokens >> d.kind) || d.kind == "precision") continue;
        if (d.kind != "uniform" && d.kind != "attribute" && d.kind != "varying") {
            line.erase(0, line.find_first_not_of(" \t\r\n"));
            out.globals += line.substr(0, line.find_last_not_of(" \t\r\n") + 1) + ";\n";
            continue;
        }
        if (!(tokens >> d.type >> d.name)) return false;
        auto bracket = d.name.find('[');
        if (bracket != string::npos) {
            char *tail;
            const unsigned long n = std::strtoul(d.name.c_str() + bracket + 1, &tail, 10);
            if (!n || n > UINT32_MAX || string(tail) != "]") return false;
            d.count = uint32_t(n);
            d.name.resize(bracket);
        }
        out.declarations.push_back(d);
    }
    return true;
}

bool layout(const Decl &d, uint32_t &cursor, std::vector<Field> &fields)
{
    uint64_t size = 16, alignment = 16;
    if (d.type == "float" || d.type == "bool" || d.type == "int") size = alignment = 4;
    else if (d.type == "vec2" || d.type == "ivec2") size = alignment = 8;
    else if (d.type == "vec3" || d.type == "ivec3") size = 12;
    else if (d.type == "mat3") size = 48;
    else if (d.type == "mat4") size = 64;
    if (d.count) {
        alignment = 16;
        size = ((size + 15) / 16) * 16 * d.count;
    }
    const uint64_t offset = (cursor + alignment - 1) / alignment * alignment;
    if (offset + size > UINT32_MAX - 15u) return false;
    fields.push_back({d.type, d.name, d.count, uint32_t(offset)});
    cursor = uint32_t(offset + size);
    return true;
}

bool valid(const RwvkBindingSlots &slots)
{
    if (slots.count && (!slots.names || !slots.offsets || !slots.sizes)) return false;
    for (uint32_t i = 0; i < slots.count; ++i)
        if (!slots.names[i]) return false;
    return true;
}

void resolve(const RwvkBindingSlots &slots, bool matrix, const std::vector<Field> &fields)
{
    for (uint32_t i = 0; i < slots.count; ++i) {
        int size = 0, offset = -1;
        for (const auto &f : fields) {
            if (f.count || f.name != slots.names[i]) continue;
            const auto &t = f.type;
            if (matrix) size = t == "mat3" ? 9 : t == "mat4" ? 16 : 0;
            else size = t == "float" ? 1 : t == "vec2" ? 2 : t == "vec3" ? 3 : t == "vec4" ? 4 : 0;
            if (size) offset = int(f.offset);
            break;
        }
        slots.sizes[i] = size;
        slots.offsets[i] = offset;
    }
}

bool translate(const char *vertex, const char *fragment, const RwvkTranslation *out, RwvkBindings *bound)
{
    if (!vertex || !fragment || !out || (!bound && !out->field) || !out->stages) return false;
    Stage stages[2];
    if (!parse(vertex, false, stages[0]) || !parse(fragment, true, stages[1])) return false;
    static const char *const slots[] = {"Position", "TexCoord0", "Normal", "GlobalColor",
                                        "BoneWeight", "BoneIndices", "Color2", "TexCoord1"};
    std::map<string, unsigned> links;
    std::set<string> samplers, uniforms;
    std::vector<Field> fields;
    uint32_t bytes = 0, inputs = 0, textures = 0;
    string block, bindings, io[2];
    for (unsigned i = 0; i < 2; ++i) {
        for (const auto &d : stages[i].declarations) {
            if (d.kind == "uniform") {
                if (d.type == "sampler2D") {
                    if (!samplers.insert(d.name).second) continue;
                    unsigned slot = d.name == "EnvMap" ? 1 : 0;
                    textures |= 1u << slot;
                    bindings += "layout(set = 0, binding = " + std::to_string(1 + slot) +
                                ") uniform sampler2D " + d.name + ";\n";
                } else if (uniforms.insert(d.name).second) {
                    if (!layout(d, bytes, fields)) return false;
                    block += "    " + d.type + " " + d.name;
                    if (d.count) block += "[" + std::to_string(d.count) + "]";
                    block += ";\n";
                }
                continue;
            }
            unsigned location;
            if (d.kind == "attribute") {
                if (i) return false;
                location = unsigned(std::find(slots, slots + 8, d.name) - slots);
                if (location >= 8) return false;
                inputs |= 1u << location;
            } else if (!i) {
                location = unsigned(links.size());
                links[d.name] = location;
            } else {
                auto it = links.find(d.name);
                location = it != links.end() ? it->second : unsigned(links.size()) + 16;
            }
            io[i] += "layout(location = " + std::to_string(location) +
                     (i || d.kind == "attribute" ? ") in " : ") out ") + d.type + " " + d.name + ";\n";
        }
    }
    string header = "#version 450\n";
    if (!block.empty()) header += "layout(std140, set = 0, binding = 0) uniform RQUniforms\n{\n" + block + "};\n";
    header += bindings;
    io[1] += "layout(location = 0) out vec4 out_FragColor;\n";
    for (unsigned i = 0; i < 2; ++i)
        io[i] = header + io[i] + stages[i].globals + stages[i].main;
    if (bound) {
        // Queue offsets are signed; reject oversized blocks before publishing any slot.
        if (bytes > INT32_MAX - 15u) return false;
        resolve(bound->vectors, false, fields);
        resolve(bound->matrices, true, fields);
        bound->bonesOffset = -1;
        bound->bonesCapacity = 0;
        bound->paddedBytes = (bytes + 15u) & ~15u;
        for (const auto &f : fields) {
            if (f.name == "Bones" && f.type == "vec4" && f.count) {
                bound->bonesOffset = int(f.offset);
                bound->bonesCapacity = f.count;
                break;
            }
        }
    }
    if (out->field)
        for (const auto &f : fields) out->field(out->user, f.name.c_str(), f.type.c_str(), f.count, f.offset);
    out->stages(out->user, io[0].c_str(), io[1].c_str(), bytes, inputs, textures);
    return true;
}
} // namespace

bool rwvkTranslate(const char *vertex, const char *fragment, const RwvkTranslation *out)
{
    return translate(vertex, fragment, out, nullptr);
}

bool rwvkTranslateBound(const char *vertex, const char *fragment, const RwvkTranslation *out, RwvkBindings *bindings)
{
    if (!bindings || !valid(bindings->vectors) || !valid(bindings->matrices)) return false;
    return translate(vertex, fragment, out, bindings);
}

// Runtime compilation for the borrowed Vulkan 1.3 renderer. Compile stages
// separately so a program pair can share either stage with another program.
#include "vktranslate.h"
#include <cstdio>
#include <vector>
#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/SPIRV/GlslangToSpv.h>

namespace {
struct Compiler {
    bool ready = glslang::InitializeProcess();
    ~Compiler() { if (ready) glslang::FinalizeProcess(); }
};
}

bool rwvkCompile(const char *source, bool vertex, RwvkSpirv receive, void *context)
{
    if (!source || !*source || !receive) return false;
    static Compiler compiler;
    if (!compiler.ready) return false;
    const auto stage = vertex ? EShLangVertex : EShLangFragment;
    glslang::TShader shader(stage);
    shader.setStrings(&source, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, stage, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
    auto flags = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
    if (!shader.parse(GetDefaultResources(), 450, false, flags)) {
        std::fprintf(stderr, "rwvk: rejected GLSL: %s\n", shader.getInfoLog());
        return false;
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(flags) || !program.getIntermediate(stage)) {
        std::fprintf(stderr, "rwvk: rejected stage: %s\n", program.getInfoLog());
        return false;
    }
    std::vector<unsigned> words;
    glslang::SpvOptions options;
    options.disableOptimizer = true;
    glslang::GlslangToSpv(*program.getIntermediate(stage), words, &options);
    return !words.empty() && receive(context, words.data(), words.size());
}

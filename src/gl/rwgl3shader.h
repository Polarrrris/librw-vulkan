#ifdef RW_VULKAN
// The GL3 shader interface implemented by the Vulkan backend.
// Shader::create takes the same GLSL as with OpenGL (shaderDecl, header_vert_src etc.),
// it's compiled to SPIR-V with glslang and cached on disk. Uniforms are packed by name
// from the registry; glUniform* calls on locations from Shader::uniformLocations work.
namespace rw {
namespace gl3 {

enum {
	MAX_UNIFORMS = 64,
	MAX_BLOCKS = 20
};

enum UniformType
{
	UNIFORM_NA,	// managed by the user
	UNIFORM_VEC4,
	UNIFORM_IVEC4,
	UNIFORM_MAT4
};

struct Uniform
{
	char *name;
	UniformType type;
	uint32 serialNum;
	int32 num;
	void *data;
};

struct UniformRegistry
{
	int32 numUniforms;
	Uniform uniforms[MAX_UNIFORMS];

	int32 numBlocks;
	char *blockNames[MAX_BLOCKS];
};

int32 registerUniform(const char *name, UniformType type = UNIFORM_NA, int32 num = 1);
int32 findUniform(const char *name);
int32 registerBlock(const char *name);
int32 findBlock(const char *name);

void setUniform(int32 id, void *data);
void flushUniforms(void);

extern UniformRegistry uniformRegistry;

struct VkShaderData;

struct Shader
{
	uint32 program;		// backend shader id
	// same number of elements as UniformRegistry::numUniforms;
	// a location is the uniform's registry index or -1 if the shader doesn't have it
	int32 *uniformLocations;
	uint32 *serialNums;
	int32 numUniforms;
	VkShaderData *vk;

	static Shader *create(const char **vsrc, const char **fsrc);
	void use(void);
	void destroy(void);
};

extern Shader *currentShader;

// glUniform* replacements: location is from Shader::uniformLocations
void vkUniformv(int32 location, int32 count, int32 components, const float32 *v);
void vkUniformiv(int32 location, int32 count, int32 components, const int32 *v);

}
}

#define glUniform1fv(loc, n, v) rw::gl3::vkUniformv(loc, n, 1, (const rw::float32*)(v))
#define glUniform2fv(loc, n, v) rw::gl3::vkUniformv(loc, n, 2, (const rw::float32*)(v))
#define glUniform3fv(loc, n, v) rw::gl3::vkUniformv(loc, n, 3, (const rw::float32*)(v))
#define glUniform4fv(loc, n, v) rw::gl3::vkUniformv(loc, n, 4, (const rw::float32*)(v))
#define glUniformMatrix4fv(loc, n, transpose, v) rw::gl3::vkUniformv(loc, n, 16, (const rw::float32*)(v))
#define glUniform1iv(loc, n, v) rw::gl3::vkUniformiv(loc, n, 1, (const rw::int32*)(v))
#define glUniform4iv(loc, n, v) rw::gl3::vkUniformiv(loc, n, 4, (const rw::int32*)(v))
#define glUniform1f(loc, x) do { rw::float32 v_[1] = { (rw::float32)(x) }; rw::gl3::vkUniformv(loc, 1, 1, v_); } while(0)
#define glUniform1i(loc, x) do { rw::int32 v_[1] = { (rw::int32)(x) }; rw::gl3::vkUniformiv(loc, 1, 1, v_); } while(0)

#endif

#ifdef RW_OPENGL

namespace rw {
namespace gl3 {

// TODO: make this dynamic
enum {
	MAX_UNIFORMS = 40,
	MAX_BLOCKS = 20
};

enum UniformType
{
	UNIFORM_NA,	// managed by the user
	UNIFORM_VEC4,
	UNIFORM_IVEC4,
	UNIFORM_MAT4
};

struct Uniform
{
	char *name;
	UniformType type;
	//bool dirty;
	uint32 serialNum;
	int32 num;
	void *data;
};

struct UniformRegistry
{
	int32 numUniforms;
	Uniform uniforms[MAX_UNIFORMS];

	int32 numBlocks;
	char *blockNames[MAX_BLOCKS];
};

int32 registerUniform(const char *name, UniformType type = UNIFORM_NA, int32 num = 1);
int32 findUniform(const char *name);
int32 registerBlock(const char *name);
int32 findBlock(const char *name);

void setUniform(int32 id, void *data);
void flushUniforms(void);

extern UniformRegistry uniformRegistry;

struct Shader
{
	GLuint program;
	// same number of elements as UniformRegistry::numUniforms
	GLint *uniformLocations;
	uint32 *serialNums;
	int32 numUniforms;	// just to be sure!

	static Shader *create(const char **vsrc, const char **fsrc);
//	static Shader *fromFiles(const char *vs, const char *fs);
//	static Shader *fromStrings(const char *vsrc, const char *fsrc);
	void use(void);
	void destroy(void);
};

extern Shader *currentShader;

}
}

#endif

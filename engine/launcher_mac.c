/* Copyright (c) 2026 Lida
   macOS start program copied into every exported app (GB02).
   Contents/MacOS/<name> -> Contents/Resources/data/{runtime,lib,app}. Build: sh engine/build_launcher_mac.sh */
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern char **environ;

static char data[PATH_MAX];

static void put(const char *key, const char *tail)
{
    char s[PATH_MAX * 2];
    snprintf(s, sizeof s, "%s/%s", data, tail);
    setenv(key, s, 1);
}

int main(int argc, char **argv)
{
    char raw[PATH_MAX], self[PATH_MAX], s[PATH_MAX * 2];
    uint32_t n = sizeof raw;
    if (_NSGetExecutablePath(raw, &n) || !realpath(raw, self)) return 4;
    for (int i = 0; i < 2; i++) {                       /* drop <name>, then MacOS */
        char *p = strrchr(self, '/');
        if (!p) return 4;
        *p = 0;
    }
    if (snprintf(data, sizeof data, "%s/Resources/data", self) >= (int)sizeof data) return 4;

    /* the user's own Python and library settings must not leak in */
    for (char **e = environ; *e;) {
        if (!strncmp(*e, "PYTHON", 6)) {
            char key[128];
            size_t k = strcspn(*e, "=");
            if (k < sizeof key) { memcpy(key, *e, k); key[k] = 0; unsetenv(key); e = environ; continue; }
        }
        e++;
    }
    unsetenv("SDL_VULKAN_LIBRARY");
    put("PYTHONHOME", "runtime");
    snprintf(s, sizeof s, "%s/lib:%s/app", data, data);
    setenv("PYTHONPATH", s, 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONSAFEPATH", "1", 1);
    setenv("PYTHONUTF8", "1", 1);
    setenv("HALO_RENDER", "sdl", 1);
    put("HALO_SDL", "app/bin/sdl/darwin-arm64/libSDL3.dylib");
    put("HALO_VULKAN", "app/bin/gpu/darwin-arm64/libMoltenVK.dylib");

    snprintf(s, sizeof s, "%s/runtime/lib/libpython.dylib", data);
    void *lib = dlopen(s, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 5; }
    int (*run)(int, char **) = (int (*)(int, char **))dlsym(lib, "Py_BytesMain");
    if (!run) { fprintf(stderr, "%s\n", dlerror()); return 5; }

    snprintf(s, sizeof s, "%s/app/start.pyc", data);
    char **a = calloc((size_t)argc + 2, sizeof *a);
    if (!a) return 4;
    a[0] = argv[0];
    a[1] = s;
    for (int i = 1; i < argc; i++) a[i + 1] = argv[i];
    return run(argc + 1, a);
}

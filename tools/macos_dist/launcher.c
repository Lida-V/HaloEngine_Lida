/* Finder entry point. Never depend on the shell's Python or current directory. */
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char raw[PATH_MAX], path[PATH_MAX], python[PATH_MAX], start[PATH_MAX];
    uint32_t cap = sizeof raw;
    if (_NSGetExecutablePath(raw, &cap) || !realpath(raw, path)) return 2;
    for (int i = 0; i < 2; ++i) {
        char *slash = strrchr(path, '/');
        if (!slash) return 2;
        *slash = 0;
    }
    if (snprintf(python, sizeof python, "%s/Resources/python/bin/python3.13", path) >= sizeof python ||
        snprintf(start, sizeof start, "%s/Resources/boot.py", path) >= sizeof start) return 2;
    char **args = calloc((size_t)argc + 7, sizeof *args);
    if (!args) return 2;
    args[0]=python; args[1]="-I"; args[2]="-B"; args[3]="-X"; args[4]="utf8"; args[5]=start;
    for (int i=1; i<argc; i++) args[5+i]=argv[i];
    execv(python,args);
    perror("HaloStudio");
    return 3;
}

/* The executable of ORSS.app. It runs launch.py with the Python inside the application and,
 * if that fails without having told the user why, says so in a dialog. Nothing else: what a
 * start does is in launch.py. */
#include <limits.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* launch.py's exit status when it has shown its own dialog */
#define TOLD 3

static int run(char *const argv[]) {
    pid_t child;
    int status;
    if (posix_spawn(&child, argv[0], NULL, NULL, argv, environ) != 0) return -1;
    if (waitpid(child, &status, 0) != child) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void tell(const char *sentence) {
    const char *file = getenv("ORSS_APP_DIALOG_FILE"); /* tests: no dialog, a file */
    if (file != NULL) {
        FILE *out = fopen(file, "a");
        if (out != NULL) {
            fprintf(out, "%s\n", sentence);
            fclose(out);
        }
        return;
    }
    char *const argv[] = {
        "/usr/bin/osascript",
        "-e", "on run argv",
        "-e", "display dialog (item 1 of argv) with title \"ORSS\" buttons {\"OK\"} "
              "default button 1 with icon caution",
        "-e", "end run",
        (char *)sentence, NULL};
    run(argv);
}

int main(int argc, char **argv) {
    char given[PATH_MAX], path[PATH_MAX];
    uint32_t size = sizeof given;
    if (_NSGetExecutablePath(given, &size) != 0 || realpath(given, path) == NULL) {
        tell("ORSS cannot start: it cannot tell where it is.");
        return 1;
    }
    for (int i = 0; i < 2; i++) { /* .../Contents/MacOS/ORSS -> .../Contents */
        char *slash = strrchr(path, '/');
        if (slash != NULL) *slash = '\0';
    }
    char python[PATH_MAX], script[PATH_MAX];
    snprintf(python, sizeof python, "%s/Resources/orss/python/bin/python3", path);
    snprintf(script, sizeof script, "%s/Resources/launch.py", path);
    char **command = calloc((size_t)argc + 5, sizeof *command);
    if (command == NULL) return 1;
    int n = 0;
    command[n++] = python;
    command[n++] = "-I";
    command[n++] = "-B";
    command[n++] = script;
    for (int i = 1; i < argc; i++) command[n++] = argv[i];
    int status = run(command);
    if (status != 0 && status != TOLD) {
        tell("ORSS cannot start: a part of the application is missing or damaged. "
             "Download it again and drag it to Applications. "
             "The log, if one was written, is in Library/Logs/ORSS in your home folder.");
    }
    return status == 0 ? 0 : 1;
}

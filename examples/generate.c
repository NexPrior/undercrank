#include <undercrank/undercrank.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    uc_request request = uc_default_request();
    if (request.abi_version != UC_ABI_VERSION) return 1;
    if (argc == 2 && !strcmp(argv[1], "--defaults")) {
        printf("ABI %u, mode required, %d steps\n", request.abi_version, request.steps);
        return 0;
    }
    if (argc != 6) {
        fprintf(stderr, "usage: uc-c TOKENIZER TEXT FL2VA VIDEO_VAE AUDIO_VAE\n");
        return 2;
    }
    uc_models models = {UC_ABI_VERSION, argv[1], argv[2], argv[3], argv[4], argv[5],
                        UC_FL2VA, NULL};
    request.prompt = "A blue cube rolling across a white table.";
    request.frames = 124;
    request.width = 768;
    request.height = 448;
    request.seed = 42;
    request.mode = UC_QUALITY;
    request.attention = UC_NATIVE;

    uc_session *session = NULL;
    uc_result *result = NULL;
    uc_status status = uc_create(&models, &session);
    if (status == UC_OK) status = uc_generate(session, &request, NULL, NULL, &result);
    if (status != UC_OK) {
        fprintf(stderr, "%s\n", uc_last_error());
    } else {
        size_t bytes, values;
        uc_rgb(result, &bytes);
        uc_pcm(result, &values);
        printf("%zu RGB bytes, %zu samples/channel\n", bytes, values / 2);
    }
    uc_release(result);
    uc_destroy(session);
    return status == UC_OK ? 0 : 1;
}

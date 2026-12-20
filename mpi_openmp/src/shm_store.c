#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "shm_store.h"

/* Chemin de repli : fichier mappe, partage par le cache de pages. */
static void fallback_path(const char *name, char *out, size_t out_size)
{
    const char *tmp = getenv("TMPDIR");
    const char *base = name;

    while (*base == '/') {
        base++;
    }
    if (tmp == NULL || tmp[0] == '\0') {
        tmp = "/tmp";
    }
    snprintf(out, out_size, "%s/%s.map", tmp, base);
}

int shm_store_create(const char *name, size_t bytes, void **addr, int *kind)
{
    int fd;
    void *p;
    char path[1024];

    *addr = NULL;

    /* Un segment homonyme d'une execution precedente peut trainer. */
    shm_unlink(name);

    fd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (fd >= 0) {
        if (ftruncate(fd, (off_t)bytes) != 0) {
            fprintf(stderr, "shm_store: ftruncate a echoue pour %s\n", name);
            close(fd);
            shm_unlink(name);
            return -1;
        }
        p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            fprintf(stderr, "shm_store: mmap a echoue pour %s\n", name);
            shm_unlink(name);
            return -1;
        }
        *addr = p;
        *kind = SHM_KIND_POSIX;
        return 0;
    }

    /* Repli fichier */
    fallback_path(name, path, sizeof(path));
    unlink(path);
    fd = open(path, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (fd < 0) {
        fprintf(stderr, "shm_store: ni shm_open (%s) ni fichier (%s)\n",
                strerror(errno), path);
        return -1;
    }
    if (ftruncate(fd, (off_t)bytes) != 0) {
        fprintf(stderr, "shm_store: ftruncate a echoue pour %s\n", path);
        close(fd);
        unlink(path);
        return -1;
    }
    p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fprintf(stderr, "shm_store: mmap a echoue pour %s\n", path);
        unlink(path);
        return -1;
    }
    *addr = p;
    *kind = SHM_KIND_FILE;
    return 0;
}

int shm_store_attach(const char *name, size_t bytes, void **addr, int writable)
{
    int fd;
    void *p;
    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;

    *addr = NULL;

    fd = shm_open(name, writable ? O_RDWR : O_RDONLY, 0);
    if (fd < 0) {
        char path[1024];
        fallback_path(name, path, sizeof(path));
        fd = open(path, writable ? O_RDWR : O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "shm_store: attachement impossible pour %s\n", name);
            return -1;
        }
    }
    p = mmap(NULL, bytes, prot, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fprintf(stderr, "shm_store: mmap (attachement) a echoue pour %s\n", name);
        return -1;
    }
    *addr = p;
    return 0;
}

void shm_store_detach(void *addr, size_t bytes)
{
    if (addr != NULL) {
        munmap(addr, bytes);
    }
}

void shm_store_unlink(const char *name)
{
    char path[1024];

    if (shm_unlink(name) == 0) {
        return;
    }
    fallback_path(name, path, sizeof(path));
    unlink(path);
}

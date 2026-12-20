/*
 * shm_store.h -- Memoire partagee entre processus (POSIX shm)
 * -----------------------------------------------------------
 * Brique de base du "serveur de donnees" : un seul segment nomme, cree par
 * le processus serveur, attache ensuite en lecture seule par TOUS les rangs
 * MPI. Les pages physiques sont partagees par le noyau : la donnee n'existe
 * qu'UNE fois en RAM, quel que soit le nombre de rangs.
 *
 * (Sans cela, chaque rang doit charger sa propre copie : c'est exactement ce
 *  que faisait l'implementation d'origine avec MPI_Bcast de TheUsers.)
 *
 * Repli automatique : si shm_open n'est pas disponible (conteneur restrictif),
 * on utilise un fichier mappe en MAP_SHARED dans un repertoire temporaire —
 * le noyau partage alors les pages via le cache de fichiers, ce qui donne le
 * meme resultat sur une meme machine.
 */
#ifndef SHM_STORE_H
#define SHM_STORE_H

#include <stddef.h>

#define SHM_KIND_POSIX 1
#define SHM_KIND_FILE  2

/*
 * Cree (ou recree) un segment nomme de `bytes` octets et le mappe en
 * lecture/ecriture. `name` doit commencer par '/' et rester court (< 31
 * caracteres, limite de PSHMNAMLEN sur macOS).
 * `kind` recoit SHM_KIND_POSIX ou SHM_KIND_FILE (repli).
 */
int  shm_store_create(const char *name, size_t bytes, void **addr, int *kind);

/* Attache un segment existant. `writable` = 0 -> PROT_READ. */
int  shm_store_attach(const char *name, size_t bytes, void **addr, int writable);

void shm_store_detach(void *addr, size_t bytes);

/* Detruit le nom (les mappings deja etablis restent valides). */
void shm_store_unlink(const char *name);

#endif /* SHM_STORE_H */

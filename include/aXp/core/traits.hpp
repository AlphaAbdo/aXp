// SPDX-License-Identifier: MIT
/**
 * @file traits.hpp
 * @brief Traits des limbs et configuration compile-time pour la bibliothèque aXp.
 *
 * Ce fichier définit :
 *   - Les macros d'annotation hôte/device (CUDA).
 *   - La détection de la disponibilité du FMA matériel.
 *   - @c limb_traits<T> : propriétés compile-time d'un type flottant IEEE-754.
 *   - @c precision_config<Limb, Bits> : calcul du nombre de limbs à partir de
 *     la largeur de stockage demandée.
 *
 * @author  aXp — Bibliothèque multi-précision flottante
 * @version 0.1.0
 */

#ifndef AXP_TRAITS_HPP
#define AXP_TRAITS_HPP

#include <cstddef>
#include <type_traits>
#include <limits>

// ---------------------------------------------------------------------------
/**
 * @name Macros d'annotation hôte/device
 * @brief Permettent la compilation croisée CPU / GPU (CUDA).
 * @{
 */

#ifdef __CUDACC__
  #define AXP_HOST_DEVICE __host__ __device__
  #define AXP_DEVICE      __device__
#else
  /** @brief Annotation vide sur CPU, @c __host__ @c __device__ sous CUDA. */
  #define AXP_HOST_DEVICE
  /** @brief Annotation vide sur CPU, @c __device__ sous CUDA. */
  #define AXP_DEVICE
#endif

/** @} */

// ---------------------------------------------------------------------------
/**
 * @name Détection du FMA matériel
 * @brief Définit @c AXP_HAS_FMA à 1 si le FMA est disponible.
 *
 * - CUDA : toujours disponible (unités FMA sur tous les SM).
 * - CPU  : disponible si compilé avec @c -mfma ou @c -march=native
 *          sur une architecture supportant FMA3 (Haswell+).
 * @{
 */

#ifdef __CUDACC__
  #define AXP_HAS_FMA 1                       ///< CUDA — FMA toujours présent.
#elif defined(__FMA__)
  #define AXP_HAS_FMA 1                       ///< CPU compilé avec -mfma.
#else
  #define AXP_HAS_FMA 0                       ///< Pas de FMA matériel.
#endif

/** @} */

namespace aXp {

// =========================================================================
/**
 * @brief Propriétés compile-time d'un type flottant servant de limb.
 *
 * @tparam T  Type flottant IEEE-754 (@c float ou @c double).
 *
 * Fournit les constantes nécessaires aux algorithmes EFT :
 *   - nombre de bits de mantisse (incluant le bit implicite),
 *   - epsilon machine,
 *   - valeurs limites (min normal, max fini).
 *
 * @pre @p T doit satisfaire @c std::is_floating_point_v<T>.
 * @pre Le radix doit être 2 (IEEE-754 binaire).
 */
// =========================================================================
template<typename T>
struct limb_traits {
    static_assert(std::is_floating_point_v<T>,
                  "aXp : le type limb doit être un type flottant");

    /** Nombre de bits de stockage par limb (sizeof × CHAR_BIT). */
    static constexpr std::size_t storage_bits =
        sizeof(T) * 8;

    /**
     * Nombre de bits de mantisse (significande), bit implicite inclus.
     * @note float → 24, double → 53.
     */
    static constexpr std::size_t mantissa_bits =
        static_cast<std::size_t>(std::numeric_limits<T>::digits);

    /** Epsilon machine = 2^{-(mantissa_bits − 1)}. */
    static constexpr T epsilon = std::numeric_limits<T>::epsilon();

    /** Plus petite valeur normale. */
    static constexpr T min_normal = std::numeric_limits<T>::min();

    /** Plus grande valeur finie. */
    static constexpr T max_finite = std::numeric_limits<T>::max();

    /** Radix (toujours 2 pour IEEE-754). */
    static constexpr int radix = std::numeric_limits<T>::radix;

    static_assert(radix == 2,
                  "aXp : seul le flottant en base 2 (IEEE-754) est supporté");
};

// =========================================================================
/**
 * @brief Configuration de précision : déduit le nombre de limbs depuis la
 *        largeur de stockage en bits.
 *
 * @tparam Limb  Type flottant de chaque limb.
 * @tparam Bits  Largeur totale de stockage en bits.
 *
 * Exemple : @c precision_config<float, 128> → 4 limbs de 32 bits chacun,
 * pour une précision mantisse effective d'environ 4 × 24 = 96 bits.
 *
 * @pre @p Bits doit être un multiple exact de la taille d'un limb.
 */
// =========================================================================
template<typename Limb, std::size_t Bits>
struct precision_config {
    static_assert(Bits > 0, "aXp : Bits doit être > 0");
    static_assert(Bits % limb_traits<Limb>::storage_bits == 0,
                  "aXp : Bits doit être un multiple exact de la taille d'un limb");

    /** Nombre de limbs dans la représentation. */
    static constexpr std::size_t limb_count =
        Bits / limb_traits<Limb>::storage_bits;

    /**
     * Précision mantisse approximative en bits (borne supérieure).
     * @note La précision réelle peut être légèrement inférieure à cause
     *       du chevauchement (overlap) entre limbs après renormalisation.
     */
    static constexpr std::size_t approx_mantissa_bits =
        limb_count * limb_traits<Limb>::mantissa_bits;

    /** Largeur de stockage en bits. */
    static constexpr std::size_t storage_bits = Bits;

    /** Type de limb utilisé. */
    using limb_type = Limb;
};

// =========================================================================
/**
 * @name Alias de configuration courants
 * @{
 */

/** Configuration 4 × float — stockage 128 bits, ~96 bits de mantisse. */
using fp128_config = precision_config<float, 128>;

/** Configuration 4 × double — stockage 256 bits, ~212 bits de mantisse. */
using fp256_config = precision_config<double, 256>;

/** @} */

} // namespace aXp

#endif // AXP_TRAITS_HPP

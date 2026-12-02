<?php
/**
 * Plugin Name: Acme Learning Assistant
 * Description: Mounts the Acme Learning assistant widget on every front-end page.
 * Version:     0.1.0
 *
 * ---------------------------------------------------------------------------
 * Install
 * ---------------------------------------------------------------------------
 * Drop this file and the widget bundle into wp-content/mu-plugins/:
 *
 *   wp-content/mu-plugins/impelsys-assistant.php      <- this file
 *   wp-content/mu-plugins/impelsys-assistant/app.js   <- packages/widget/dist/shopsage.js
 *
 * mu-plugins ("must-use") load automatically with no activation step and cannot be
 * switched off from the admin screen, which is what you want for something that has
 * to be on every page. The directory may not exist yet - create it.
 *
 * The backend address defaults to the local development port. Override it in
 * wp-config.php rather than editing this file, so an environment change is not a
 * code change:
 *
 *   define( 'IMPELSYS_ASSISTANT_BACKEND', 'https://assistant.acme-learning.example' );
 *
 * ---------------------------------------------------------------------------
 * Why the bundle is copied in rather than linked
 * ---------------------------------------------------------------------------
 * The assistant backend serves the API only - it has no static-file route - so the
 * bundle has to be served by something. Serving it from WordPress itself keeps it on
 * the same origin as the page, which means no CORS considerations for the script and
 * nothing extra to keep running. Only the API calls are cross-origin, and the backend
 * already allows them.
 *
 * Re-copy the bundle after `npm run build -w @shopsage/widget`; nothing here watches it.
 */

declare( strict_types = 1 );

// Direct access to a plugin file should do nothing.
if ( ! defined( 'ABSPATH' ) ) {
	exit;
}

const IMPELSYS_ASSISTANT_HANDLE = 'impelsys-assistant';

/**
 * Where the assistant API lives.
 *
 * Not a hardcoded literal: the same site runs against a local backend in development
 * and a deployed one in production, and that difference belongs in wp-config.php.
 */
function impelsys_assistant_backend_url(): string {
	if ( defined( 'IMPELSYS_ASSISTANT_BACKEND' ) ) {
		return (string) constant( 'IMPELSYS_ASSISTANT_BACKEND' );
	}

	return 'http://localhost:3100';
}

/**
 * Register and enqueue the widget on the front end only.
 *
 * Deliberately not on admin screens or the login page: the assistant is for visitors,
 * and a custom element injected into wp-admin is a support ticket waiting to happen.
 */
function impelsys_assistant_enqueue(): void {
	if ( is_admin() ) {
		return;
	}

	$relative = 'impelsys-assistant/app.js';
	$path     = WPMU_PLUGIN_DIR . '/' . $relative;

	// A missing bundle is the most likely installation mistake, and a silent one:
	// the page renders perfectly and the launcher simply never appears. Say so in the
	// error log rather than leaving someone to guess.
	if ( ! file_exists( $path ) ) {
		error_log(
			'Acme Learning Assistant: widget bundle not found at ' . $path
			. ' - copy packages/widget/dist/shopsage.js there.'
		);

		return;
	}

	wp_enqueue_script(
		IMPELSYS_ASSISTANT_HANDLE,
		WPMU_PLUGIN_URL . '/' . $relative,
		array(),
		// The file's own modification time, so a rebuilt bundle busts the browser cache
		// without anyone remembering to bump a version number.
		(string) filemtime( $path ),
		array(
			'in_footer' => true,
			'strategy'  => 'defer',
		)
	);
}
add_action( 'wp_enqueue_scripts', 'impelsys_assistant_enqueue' );

/**
 * Add the `data-backend-url` attribute the widget reads to mount itself.
 *
 * WordPress has no API for arbitrary script attributes, so the tag is filtered on the
 * way out. The widget reads this from `document.currentScript` at execution time, which
 * is why the attribute has to be on the tag itself rather than passed some other way.
 *
 * @param string $tag    The full <script> tag.
 * @param string $handle The script's registered handle.
 */
function impelsys_assistant_script_attributes( string $tag, string $handle ): string {
	if ( IMPELSYS_ASSISTANT_HANDLE !== $handle ) {
		return $tag;
	}

	$attribute = sprintf(
		' data-backend-url="%s"',
		esc_url( impelsys_assistant_backend_url() )
	);

	return str_replace( ' src=', $attribute . ' src=', $tag );
}
add_filter( 'script_loader_tag', 'impelsys_assistant_script_attributes', 10, 2 );

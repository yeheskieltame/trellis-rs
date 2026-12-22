// C ABI over the vendored xatlas (namespace cumesh_xatlas), mirroring
// CuMesh/third_party/xatlas/binding.cpp.
#include "xatlas.h"

using namespace cumesh_xatlas;

extern "C" {

struct XaChartOptions {
	float max_chart_area;
	float max_boundary_length;
	float normal_deviation_weight;
	float roundness_weight;
	float straightness_weight;
	float normal_seam_weight;
	float texture_seam_weight;
	float max_cost;
	uint32_t max_iterations;
	bool use_input_mesh_uvs;
	bool fix_winding;
};

struct XaPackOptions {
	uint32_t max_chart_size;
	uint32_t padding;
	float texels_per_unit;
	uint32_t resolution;
	bool bilinear;
	bool block_align;
	bool brute_force;
	bool rotate_charts;
	bool rotate_charts_to_axis;
};

void *xa_create() { return Create(); }

void xa_destroy(void *atlas) { Destroy((Atlas *)atlas); }

int xa_add_mesh(void *atlas, const float *positions, uint32_t vertex_count, const uint32_t *indices, uint32_t index_count, uint32_t mesh_count_hint) {
	MeshDecl decl;
	decl.vertexCount = vertex_count;
	decl.vertexPositionData = positions;
	decl.vertexPositionStride = sizeof(float) * 3;
	decl.indexCount = index_count;
	decl.indexData = indices;
	decl.indexFormat = IndexFormat::UInt32;
	return (int)AddMesh((Atlas *)atlas, decl, mesh_count_hint);
}

void xa_compute_charts(void *atlas, const XaChartOptions *o) {
	ChartOptions c;
	c.maxChartArea = o->max_chart_area;
	c.maxBoundaryLength = o->max_boundary_length;
	c.normalDeviationWeight = o->normal_deviation_weight;
	c.roundnessWeight = o->roundness_weight;
	c.straightnessWeight = o->straightness_weight;
	c.normalSeamWeight = o->normal_seam_weight;
	c.textureSeamWeight = o->texture_seam_weight;
	c.maxCost = o->max_cost;
	c.maxIterations = o->max_iterations;
	c.useInputMeshUvs = o->use_input_mesh_uvs;
	c.fixWinding = o->fix_winding;
	ComputeCharts((Atlas *)atlas, c);
}

void xa_pack_charts(void *atlas, const XaPackOptions *o) {
	PackOptions p;
	p.maxChartSize = o->max_chart_size;
	p.padding = o->padding;
	p.texelsPerUnit = o->texels_per_unit;
	p.resolution = o->resolution;
	p.bilinear = o->bilinear;
	p.blockAlign = o->block_align;
	p.bruteForce = o->brute_force;
	p.rotateCharts = o->rotate_charts;
	p.rotateChartsToAxis = o->rotate_charts_to_axis;
	PackCharts((Atlas *)atlas, p);
}

// width, height, mesh count, chart count
void xa_atlas_info(const void *atlas, uint32_t *out) {
	const Atlas *a = (const Atlas *)atlas;
	out[0] = a->width;
	out[1] = a->height;
	out[2] = a->meshCount;
	out[3] = a->chartCount;
}

// vertex count, index count, chart count
void xa_mesh_info(const void *atlas, uint32_t mesh, uint32_t *out) {
	const Mesh &m = ((const Atlas *)atlas)->meshes[mesh];
	out[0] = m.vertexCount;
	out[1] = m.indexCount;
	out[2] = m.chartCount;
}

void xa_mesh_chart_faces(const void *atlas, uint32_t mesh, uint32_t *face_counts) {
	const Mesh &m = ((const Atlas *)atlas)->meshes[mesh];
	for (uint32_t i = 0; i < m.chartCount; i++)
		face_counts[i] = m.chartArray[i].faceCount;
}

// Raw (unnormalised) atlas uvs; the caller divides by width/height like binding.cpp.
void xa_mesh_read(const void *atlas, uint32_t mesh, uint32_t *xref, float *uv, uint32_t *indices) {
	const Mesh &m = ((const Atlas *)atlas)->meshes[mesh];
	for (uint32_t i = 0; i < m.vertexCount; i++) {
		xref[i] = m.vertexArray[i].xref;
		uv[2 * i + 0] = m.vertexArray[i].uv[0];
		uv[2 * i + 1] = m.vertexArray[i].uv[1];
	}
	for (uint32_t i = 0; i < m.indexCount; i++)
		indices[i] = m.indexArray[i];
}

}

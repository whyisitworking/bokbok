#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// Adds up one workgroup's sums and sums of squares, for a normalisation to add up over all workgroups.
shared vec4 parts[2 * gl_WorkGroupSize.x];
void store_moments(vec4 sum, vec4 squares) {
  sum = subgroupAdd(sum);
  squares = subgroupAdd(squares);
  if (gl_NumSubgroups > 1) {
    if (subgroupElect()) {
      parts[2 * gl_SubgroupID] = sum;
      parts[2 * gl_SubgroupID + 1] = squares;
    }
    barrier();
    if (gl_LocalInvocationIndex == 0) {
      sum = squares = vec4(0);
      for (uint i = 0; i < gl_NumSubgroups; ++i) {
        sum += parts[2 * i];
        squares += parts[2 * i + 1];
      }
    }
  }
  if (gl_LocalInvocationIndex == 0) {
    int at = 2 * int(gl_WorkGroupID.x * gl_NumWorkGroups.y + gl_WorkGroupID.y);
    moments[at] = sum;
    moments[at + 1] = squares;
  }
}

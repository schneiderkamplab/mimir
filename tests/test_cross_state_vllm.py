"""Cross-state projection packing and recurrent paged-cache allocation contracts."""
import torch
import pytest
from transformers import Mimir2Config
from vllm.model_executor.models.mimir2 import pack_weights, recurrence_steps


@pytest.mark.parametrize('level', ['H', 'L'])
def test_cross_state_split_projection_packing(level):
    prefix = f'model.{level}_module.cross_injection.'
    weights = [(prefix + name + '.weight', torch.full((16,16), float(i)))
               for i, name in enumerate(['gate_proj','q_proj','k_proj','v_proj','o_proj'])]
    packed = dict(pack_weights(weights))
    assert set(packed) == {prefix + n + '.weight' for n in ['gate_query','key_value','o_proj']}
    torch.testing.assert_close(packed[prefix+'gate_query.weight'], torch.cat([weights[0][1],weights[1][1]]))
    torch.testing.assert_close(packed[prefix+'key_value.weight'], torch.cat([weights[2][1],weights[3][1]]))
    with pytest.raises(ValueError, match='Incomplete projection'):
        dict(pack_weights(weights[1:]))
    with pytest.raises(ValueError, match='Mixed packed and split'):
        dict(pack_weights(weights + [(prefix+'gate_query.weight',torch.zeros(32,16))]))


def test_cross_recurrence_slots_cover_declared_cache():
    config = Mimir2Config(num_hidden_layers=6,recurrent_cross_attention=True)
    slots=[]
    for level in ['H','L']:
        for step in recurrence_steps(config,level):
            slots += [step*(config.num_layers_per_stack+1)+i for i in range(config.num_layers_per_stack+1)]
    assert sorted(slots)==list(range(config.num_hidden_layers))

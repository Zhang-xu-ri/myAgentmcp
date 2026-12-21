"""Bounded paired observations, selected by caller-reported input overlap."""
import json


def related_passing_controls(before, after, controls, differences):
    from .contract_verification import _bounded_value, _json

    def inputs(value):
        if not isinstance(value,dict):
            return None
        items=value.get('inputs')
        if isinstance(items,list):
            items={str(i):v for i,v in enumerate(items)}
            shape='list'
        else:
            shape='dict'
        if not isinstance(items,dict) or not 1 <= len(items) <= 16:
            return None
        if any(not isinstance(k,str) or len(k)>100 or type(v) not in (str,int,float,bool,type(None))
               for k,v in items.items()) or len(_json(items).encode('utf8'))>1200:
            return None
        return shape,{key:_json(value) for key,value in items.items()}

    stable=[]
    for name in controls[:128]:
        item=inputs(before[name])
        if item and item==inputs(after[name]):
            stable.append((name,item))
    pairs=[]
    used=0
    for failure in [row for row in differences if row.get('matches_declared_change') is False][:4]:
        name=failure['id']
        item=inputs(before.get(name))
        if not item or item!=inputs(after.get(name)):
            continue
        shape,values=item
        ranked=[]
        for control,(other_shape,other_values) in stable:
            if shape!=other_shape or values.keys()!=other_values.keys():
                continue
            shared=[key for key in values if values[key]==other_values[key]]
            different=[key for key in values if values[key]!=other_values[key]]
            if not shared or not different:
                continue
            ranked.append((-len(shared),len(different),control,shared,different))
        if not ranked:
            continue
        _,_,control,shared,different=min(ranked)
        pair={'failure_id':name,'control_id':control,
              'shared_input_fields':shared,'different_input_fields':different,
              'control_observation':_bounded_value(after[control]),
              'comparison':'control_equal_HEAD_and_candidate; inputs_equal_between_runs'}
        cost=len(json.dumps(pair,ensure_ascii=False).encode('utf8'))
        if used+cost>2200:
            continue
        pairs.append(pair)
        used+=cost
        if len(pairs)==2:
            break
    if not pairs:
        return None
    return {'pairs':pairs,'exhaustive':False,'control_pool_limited':len(controls)>128,
            'scope':'Selected by equal scalar fields in caller-reported inputs. Inputs are probe metadata, '
                    'not an independently captured call trace. Similarity is not proof of cause, identity or coverage.',
            'instruction':'Compare these passing observations with the failed fields before broadening the edit. '
                          'Preserve their observed behavior and replay the unchanged checks.'}

import { Box, Flex, HStack, Text, VisuallyHidden, type SystemStyleObject } from '@chakra-ui/react';
import {
  DndContext,
  DragOverlay,
  KeyboardSensor,
  useSensor,
  useSensors,
  type DragEndEvent,
  type DragStartEvent,
} from '@dnd-kit/core';
import { restrictToWindowEdges } from '@dnd-kit/modifiers';
import { sortableKeyboardCoordinates } from '@dnd-kit/sortable';
import { GalleryDragCursor, GalleryDragScope } from '@features/gallery/utility';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useWorkbenchFocus, useWorkbenchFocusTarget } from '@workbench/focusRegions';
import { WidgetIcon } from '@workbench/iconResolver';
import { PROJECT_CONTENT_PANEL_ID } from '@workbench/projects/projectTabsA11y';
import { WidgetBar, type WidgetBarGroup } from '@workbench/widget-frame';
import { FloatingWidgetLayer } from '@workbench/widget-frame/FloatingWidgetLayer';
import { GraphPreviewInvokeScopeContext } from '@workbench/widget-frame/graphPreviewInvoke';
import {
  getRegionDropState,
  isWidgetDndData,
  isWidgetInstanceDragData,
  resolveWidgetDragEnd,
  type ActiveWidgetDrag,
  workbenchAutoScroll,
  widgetCollisionDetection,
} from '@workbench/widgetDnd';
import { resolveWidgetLabel } from '@workbench/widgetLabels';
import {
  activateRailPlacement,
  closeWidgetPlacement,
  dispatchWidgetDragEndPlacement,
  dockFloatingPlacement,
  openWidgetPlacement,
  removeFloatingPlacement,
} from '@workbench/widgetPlacementCommands';
import { areWidgetPlacementProjectsEqual, getWidgetPlacementProject } from '@workbench/widgetPlacementMeta';
import { createWidgetRegionViewModelFromState, getWidgetRegionItems } from '@workbench/widgetRegionViewModel';
import { getWidgetById, getWidgetsForRegion, widgetRegistrationFailures } from '@workbench/widgetRegistry';
import { useActiveProjectId, useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { Activity, useCallback, useMemo, useState, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';

import { BottomPanel } from './BottomPanel';
import { CenterArea } from './CenterArea';
import { DocumentTitleProgress } from './DocumentTitleProgress';
import {
  HoldToDragSensor,
  PrimaryMouseSensor,
  TOUCH_DRAG_HOLD_DELAY_MS,
  TOUCH_DRAG_MOVE_TOLERANCE_PX,
} from './holdToDragSensor';
import { LayoutUndoNotices } from './LayoutUndoNotices';
import { WorkbenchNotificationToaster } from './notifications';
import { LeftPanel, RightPanel } from './Panels';
import { PasteMediaRuntime } from './PasteMediaRuntime';
import { ProjectConflictBanner } from './ProjectConflictBanner';
import { QueueRecoveryBanner } from './QueueRecoveryBanner';
import { StatusBar } from './StatusBar';
import { GraphPreviewInvokeScope, TopBar } from './topbar';

const DND_MODIFIERS = [restrictToWindowEdges];

/** Narrow viewports and touch-phone landscapes overlay one side panel at a time so the center stage stays usable. */
const COMPACT_WORKBENCH_QUERY = '(max-width: 767px), ((pointer: coarse) and (max-height: 500px))';
// Two 350px docks, two 44px rails and at least 320px for the workspace.
const SINGLE_DOCK_QUERY = '(width < 1108px)';
type ShellLayout = 'compact' | 'single' | 'both';
const subscribeShellLayout = (onChange: () => void): (() => void) => {
  if (typeof globalThis.matchMedia !== 'function') {
    return () => undefined;
  }
  const queries = [COMPACT_WORKBENCH_QUERY, SINGLE_DOCK_QUERY].map((query) => globalThis.matchMedia(query));
  for (const query of queries) {
    query.addEventListener('change', onChange);
  }
  return () => {
    for (const query of queries) {
      query.removeEventListener('change', onChange);
    }
  };
};
const getServerLayout = (): ShellLayout => 'both';
const getShellLayout = (): ShellLayout => {
  if (typeof globalThis.matchMedia !== 'function') {
    return 'both';
  }
  return globalThis.matchMedia(COMPACT_WORKBENCH_QUERY).matches
    ? 'compact'
    : globalThis.matchMedia(SINGLE_DOCK_QUERY).matches
      ? 'single'
      : 'both';
};

const COMPACT_DRAWER_CSS: SystemStyleObject = {
  bg: 'bg.subtle',
  bottom: 0,
  display: 'flex',
  maxW: 'full',
  position: 'absolute',
  shadow: 'lg',
  top: 0,
  w: 'min(100%, 24rem)',
  zIndex: 20,
  '& > [role="group"]': {
    h: 'full',
    w: 'full',
  },
  '& [role="separator"]': {
    display: 'none',
  },
};

export const WorkbenchShell = () => {
  const { layout, notifications, widgets } = useWorkbenchCommands();
  const { focusFloating, focusRegion, registerHiddenPanel } = useWorkbenchFocus();
  const getFocusTarget = useWorkbenchFocusTarget();
  const { t } = useTranslation();
  const shellLayout = useSyncExternalStore(subscribeShellLayout, getShellLayout, getServerLayout);
  const isCompactLayout = shellLayout === 'compact';
  const [compactDrawerSide, setCompactDrawerSide] = useState<'left' | 'right' | null>(null);
  const panels = useActiveProjectSelector((project) => project.layout.panels);
  const projectId = useActiveProjectId();
  const projectName = useActiveProjectSelector((project) => project.name);
  const leftRegion = useActiveProjectSelector((project) => project.widgetRegions.left);
  const rightRegion = useActiveProjectSelector((project) => project.widgetRegions.right);
  // Placement only: a window's geometry, mode, and stacking change without re-rendering the shell or its rails.
  const placementProject = useActiveProjectSelector(getWidgetPlacementProject, areWidgetPlacementProjectsEqual);
  const { floatingPlacements } = placementProject;
  const sensors = useSensors(
    useSensor(PrimaryMouseSensor, { activationConstraint: { distance: 6 } }),
    useSensor(HoldToDragSensor, {
      activationConstraint: { delay: TOUCH_DRAG_HOLD_DELAY_MS, tolerance: TOUCH_DRAG_MOVE_TOLERANCE_PX },
    }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates })
  );
  const [activeDrag, setActiveDrag] = useState<ActiveWidgetDrag | null>(null);
  const getWidgetLabel = useCallback(
    (manifest: Parameters<typeof resolveWidgetLabel>[0]) => resolveWidgetLabel(manifest, t),
    [t]
  );
  const leftRegionViewModel = useMemo(
    () =>
      createWidgetRegionViewModelFromState({
        floatingWidgets: floatingPlacements,
        region: 'left',
        regionState: leftRegion,
        widgetInstances: placementProject.widgetInstances,
        widgets: getWidgetsForRegion('left'),
        getWidgetLabel,
      }),
    [floatingPlacements, getWidgetLabel, leftRegion, placementProject.widgetInstances]
  );
  const rightRegionViewModel = useMemo(
    () =>
      createWidgetRegionViewModelFromState({
        floatingWidgets: floatingPlacements,
        region: 'right',
        regionState: rightRegion,
        widgetInstances: placementProject.widgetInstances,
        widgets: getWidgetsForRegion('right'),
        getWidgetLabel,
      }),
    [floatingPlacements, getWidgetLabel, placementProject.widgetInstances, rightRegion]
  );
  const leftMenuItems = useMemo(() => getWidgetRegionItems(leftRegionViewModel), [leftRegionViewModel]);
  const rightMenuItems = useMemo(() => getWidgetRegionItems(rightRegionViewModel), [rightRegionViewModel]);
  const leftRailItems = useMemo(
    () => leftRegionViewModel.placedItems.filter((item) => item.status !== 'disabled'),
    [leftRegionViewModel]
  );
  const rightRailItems = useMemo(
    () => rightRegionViewModel.placedItems.filter((item) => item.status !== 'disabled'),
    [rightRegionViewModel]
  );
  const canShowLeftPanel = leftRailItems.some((item) => item.id === leftRegion.activeInstanceId);
  const canShowRightPanel = rightRailItems.some((item) => item.id === rightRegion.activeInstanceId);
  const isLeftPanelShown = panels.isLeftOpen && !leftRegion.isCollapsed && canShowLeftPanel;
  const isRightPanelShown = panels.isRightOpen && !rightRegion.isCollapsed && canShowRightPanel;
  const presetId = useActiveProjectSelector((project) => project.layout.presetId);
  const [preferredSide, setPreferredSide] = useState<'left' | 'right'>('left');
  const [lastLayout, setLastLayout] = useState({ projectId, presetId, leftRegion, rightRegion, shellLayout });
  const leftChanged = lastLayout.leftRegion !== leftRegion;
  const rightChanged = lastLayout.rightRegion !== rightRegion;
  const presetChanged = lastLayout.presetId !== presetId;
  if (
    lastLayout.projectId !== projectId ||
    presetChanged ||
    leftChanged ||
    rightChanged ||
    lastLayout.shellLayout !== shellLayout
  ) {
    setLastLayout({ projectId, presetId, leftRegion, rightRegion, shellLayout });
    if (lastLayout.projectId !== projectId) {
      setCompactDrawerSide(null);
      setPreferredSide('left');
    } else if (
      isCompactLayout &&
      presetChanged &&
      lastLayout.leftRegion.activeInstanceId !== leftRegion.activeInstanceId &&
      isLeftPanelShown
    ) {
      setCompactDrawerSide('left');
    } else if (shellLayout === 'single') {
      if (presetChanged) {
        setPreferredSide('left');
      } else if (lastLayout.shellLayout !== 'single') {
        const target = getFocusTarget();
        setPreferredSide(target?.kind === 'region' && target.region === 'right' ? 'right' : 'left');
      } else if (leftChanged !== rightChanged) {
        setPreferredSide(leftChanged ? 'left' : 'right');
      }
    }
  }
  const hiddenSide =
    shellLayout === 'single' && isLeftPanelShown && isRightPanelShown
      ? preferredSide === 'left'
        ? 'right'
        : 'left'
      : null;
  const bindHiddenPanel = useCallback(
    (element: HTMLDivElement | null) => {
      if (element && hiddenSide) {
        return registerHiddenPanel(hiddenSide, () => {
          flushWorkbenchDrafts();
          setPreferredSide(hiddenSide);
        });
      }
    },
    [hiddenSide, registerHiddenPanel]
  );
  const activeCompactDrawerSide = isCompactLayout
    ? isLeftPanelShown && isRightPanelShown
      ? compactDrawerSide
      : isLeftPanelShown
        ? 'left'
        : isRightPanelShown
          ? 'right'
          : null
    : null;
  const isLeftDrawerShown = activeCompactDrawerSide === 'left';
  const isRightDrawerShown = activeCompactDrawerSide === 'right';
  const closeCompactDrawer = useCallback(() => {
    if (isLeftPanelShown) {
      layout.setRegionCollapsed('left', true);
    }
    if (isRightPanelShown) {
      layout.setRegionCollapsed('right', true);
    }
    setCompactDrawerSide(null);
  }, [isLeftPanelShown, isRightPanelShown, layout]);
  const leftDropState = useMemo(
    () => getRegionDropState(placementProject, activeDrag, 'left', getWidgetById),
    [activeDrag, placementProject]
  );
  const rightDropState = useMemo(
    () => getRegionDropState(placementProject, activeDrag, 'right', getWidgetById),
    [activeDrag, placementProject]
  );
  const bottomDropState = useMemo(
    () => getRegionDropState(placementProject, activeDrag, 'bottom', getWidgetById),
    [activeDrag, placementProject]
  );

  useMountEffect(() => {
    for (const failure of widgetRegistrationFailures) {
      notifications.recordWidgetFailure(failure);
    }
  });

  const handleDragStart = useCallback(
    (event: DragStartEvent) => {
      const activeData = event.active.data.current;

      if (!isWidgetInstanceDragData(activeData)) {
        return;
      }

      const instance = placementProject.widgetInstances[activeData.instanceId];
      const widget = instance ? getWidgetById(instance.typeId) : undefined;

      if (!instance || !widget) {
        return;
      }

      setActiveDrag({
        fromRegion: activeData.region,
        icon: widget.manifest.icon,
        instanceId: activeData.instanceId,
        label: instance.title ?? getWidgetLabel(widget.manifest),
        typeId: instance.typeId,
      });
    },
    [getWidgetLabel, placementProject.widgetInstances]
  );

  const handleDragEnd = useCallback(
    (event: DragEndEvent) => {
      const activeData = event.active.data.current;
      const overData = event.over?.data.current ?? null;

      setActiveDrag(null);

      if (!isWidgetInstanceDragData(activeData) || !isWidgetDndData(overData)) {
        return;
      }

      const resolution = resolveWidgetDragEnd(placementProject, activeData, overData, getWidgetById);

      if (!resolution) {
        return;
      }

      dispatchWidgetDragEndPlacement({ resolution, widgets });
    },
    [placementProject, widgets]
  );
  const handleDragCancel = useCallback(() => setActiveDrag(null), []);
  // Focus follows each of these: into the window a marker shows or the region a tab shows in, into the region a window
  // docks to, and into a center that gets its view back when the window is removed. A tab that collapses its region
  // shows nothing, and the move gives up.
  const handleSelect = useCallback(
    (region: WidgetBarGroup['region'], instanceId: string) => {
      if (region === hiddenSide && (region === 'left' ? leftRegion : rightRegion).activeInstanceId === instanceId) {
        focusRegion(region, placementProject.widgetInstances[instanceId]?.typeId);
        return;
      }
      if (isCompactLayout) {
        const oppositeRegion = region === 'left' ? 'right' : 'left';
        const oppositeOpen = oppositeRegion === 'left' ? isLeftPanelShown : isRightPanelShown;
        const currentShown = region === 'left' ? isLeftPanelShown : isRightPanelShown;
        const currentRegionState = region === 'left' ? leftRegion : rightRegion;

        if (oppositeOpen) {
          layout.setRegionCollapsed(oppositeRegion, true);
        }
        setCompactDrawerSide(region);

        // If both panels were open from a desktop layout, the first tap reveals this drawer instead of collapsing it.
        if (activeCompactDrawerSide === null && currentShown && currentRegionState.activeInstanceId === instanceId) {
          focusRegion(region, placementProject.widgetInstances[instanceId]?.typeId);
          return;
        }
      }

      const activated = activateRailPlacement({ instanceId, project: placementProject, region, widgets });

      if (activated === 'window') {
        focusFloating(instanceId);
      } else if (activated === 'tab') {
        focusRegion(region, placementProject.widgetInstances[instanceId]?.typeId);
      }
    },
    [
      activeCompactDrawerSide,
      focusFloating,
      focusRegion,
      hiddenSide,
      isCompactLayout,
      isLeftPanelShown,
      isRightPanelShown,
      layout,
      leftRegion,
      placementProject,
      rightRegion,
      widgets,
    ]
  );
  const handleDock = useCallback(
    (instanceId: string) => {
      const typeId = placementProject.widgetInstances[instanceId]?.typeId;
      const returnRegion = dockFloatingPlacement({ instanceId, project: placementProject, widgets });

      if (returnRegion && typeId) {
        focusRegion(returnRegion, typeId);
      }
    },
    [focusRegion, placementProject, widgets]
  );
  const handleRemoveFloating = useCallback(
    (instanceId: string) => {
      const typeId = placementProject.widgetInstances[instanceId]?.typeId;
      const removed = removeFloatingPlacement({ instanceId, project: placementProject, widgets });

      if (!removed) {
        return;
      }

      // The marker's menu that asked and the marker itself are both gone.
      if (removed.restoresCenter) {
        focusRegion('center', typeId);
        return;
      }

      const isRailPanelShown =
        removed.returnRegion === 'left' ? isLeftPanelShown : removed.returnRegion === 'right' && isRightPanelShown;

      focusRegion(isRailPanelShown ? removed.returnRegion : 'center');
    },
    [focusRegion, isLeftPanelShown, isRightPanelShown, placementProject, widgets]
  );
  // The enable menu stays open and keeps focus, so removing a window from it moves none.
  const toggleRailItem = useCallback(
    (region: WidgetBarGroup['region'], item: (typeof leftMenuItems)[number]) =>
      item.isEnabled && item.isFloating
        ? removeFloatingPlacement({ instanceId: item.id, project: placementProject, widgets })
        : item.isEnabled
          ? closeWidgetPlacement({ widgets, getWidgetById, instanceId: item.id, project: placementProject, region })
          : openWidgetPlacement({
              widgets,
              getWidgetsForRegion,
              options: { createNew: item.allowMultiple, preferredRegions: [region] },
              typeId: item.typeId,
            }),
    [placementProject, widgets]
  );
  const handleToggleLeft = useCallback(
    (item: (typeof leftMenuItems)[number]) => toggleRailItem('left', item),
    [toggleRailItem]
  );
  const handleToggleRight = useCallback(
    (item: (typeof rightMenuItems)[number]) => toggleRailItem('right', item),
    [toggleRailItem]
  );
  const leftVisible = isCompactLayout ? isLeftDrawerShown : isLeftPanelShown && hiddenSide !== 'left';
  const rightVisible = isCompactLayout ? isRightDrawerShown : isRightPanelShown && hiddenSide !== 'right';
  const leftRailGroups = useMemo(
    () => [
      {
        activeId: leftVisible ? leftRegion.activeInstanceId : null,
        dropState: leftDropState,
        railItems: leftRailItems,
        region: 'left' as const,
      },
    ],
    [leftVisible, leftDropState, leftRailItems, leftRegion.activeInstanceId]
  );
  const rightRailGroups = useMemo(
    () => [
      {
        activeId: rightVisible ? rightRegion.activeInstanceId : null,
        dropState: rightDropState,
        railItems: rightRailItems,
        region: 'right' as const,
      },
    ],
    [rightVisible, rightDropState, rightRailItems, rightRegion.activeInstanceId]
  );

  return (
    <DndContext
      autoScroll={workbenchAutoScroll}
      collisionDetection={widgetCollisionDetection}
      modifiers={DND_MODIFIERS}
      sensors={sensors}
      onDragCancel={handleDragCancel}
      onDragEnd={handleDragEnd}
      onDragStart={handleDragStart}
    >
      <GalleryDragScope value>
        <GraphPreviewInvokeScopeContext value={GraphPreviewInvokeScope}>
          <Flex
            direction="column"
            h="100dvh"
            pb="env(safe-area-inset-bottom, 0px)"
            pl="env(safe-area-inset-left, 0px)"
            pr="env(safe-area-inset-right, 0px)"
            w="full"
          >
            <WorkbenchNotificationToaster />
            <LayoutUndoNotices />
            <DocumentTitleProgress />
            <TopBar />
            <ProjectConflictBanner />
            <QueueRecoveryBanner />

            <Flex aria-labelledby="workbench-project-heading" as="main" flex="1" minH="0" overflow="hidden">
              <VisuallyHidden as="h1" id="workbench-project-heading">
                {projectName}
              </VisuallyHidden>
              {/* Use a named content region: the project switcher is no longer a tablist. */}
              <Flex
                aria-labelledby="workbench-project-heading"
                flex="1"
                ref={bindHiddenPanel}
                id={PROJECT_CONTENT_PANEL_ID}
                minH="0"
                overflow="hidden"
                role="region"
              >
                <WidgetBar
                  edgeRegion={leftVisible ? 'left' : 'center'}
                  groups={leftRailGroups}
                  menuItems={leftMenuItems}
                  projectId={projectId}
                  side="left"
                  onDock={handleDock}
                  onRemoveFloating={handleRemoveFloating}
                  onSelect={handleSelect}
                  onToggle={handleToggleLeft}
                />
                {!isCompactLayout && isLeftPanelShown ? (
                  <Activity mode={leftVisible ? 'visible' : 'hidden'}>
                    <LeftPanel instanceId={leftRegion.activeInstanceId} />
                  </Activity>
                ) : null}
                <Flex flex="1" minH="0" minW={isCompactLayout ? '0' : '320px'} overflow="hidden" position="relative">
                  <CenterArea />
                  {activeCompactDrawerSide !== null ? (
                    <Box
                      aria-hidden="true"
                      bg="blackAlpha.500"
                      inset="0"
                      position="absolute"
                      zIndex={15}
                      onClick={closeCompactDrawer}
                    />
                  ) : null}
                  {isLeftDrawerShown ? (
                    <Box borderEndWidth="1px" css={COMPACT_DRAWER_CSS} data-compact-drawer="left" insetInlineStart="0">
                      <LeftPanel instanceId={leftRegion.activeInstanceId} />
                    </Box>
                  ) : null}
                  {isRightDrawerShown ? (
                    <Box borderStartWidth="1px" css={COMPACT_DRAWER_CSS} data-compact-drawer="right" insetInlineEnd="0">
                      <RightPanel instanceId={rightRegion.activeInstanceId} />
                    </Box>
                  ) : null}
                </Flex>
                {!isCompactLayout && isRightPanelShown ? (
                  <Activity mode={rightVisible ? 'visible' : 'hidden'}>
                    <RightPanel instanceId={rightRegion.activeInstanceId} />
                  </Activity>
                ) : null}
                <WidgetBar
                  edgeRegion={rightVisible ? 'right' : 'center'}
                  groups={rightRailGroups}
                  menuItems={rightMenuItems}
                  projectId={projectId}
                  side="right"
                  onDock={handleDock}
                  onRemoveFloating={handleRemoveFloating}
                  onSelect={handleSelect}
                  onToggle={handleToggleRight}
                />
              </Flex>
            </Flex>

            <BottomPanel />
            <StatusBar dropState={bottomDropState} iconsOnly={isCompactLayout} />
          </Flex>
          <FloatingWidgetLayer />
          <GalleryDragCursor />
          <PasteMediaRuntime />
          {/* Allow pointer events through the full-size drag overlay so another finger can reach Preview pinch
              handlers. */}
          <DragOverlay style={DRAG_OVERLAY_STYLE}>
            {activeDrag ? <WidgetDragPreview activeDrag={activeDrag} /> : null}
          </DragOverlay>
        </GraphPreviewInvokeScopeContext>
      </GalleryDragScope>
    </DndContext>
  );
};

const DRAG_OVERLAY_STYLE = { pointerEvents: 'none' } as const;

const WidgetDragPreview = ({ activeDrag }: { activeDrag: ActiveWidgetDrag }) => (
  <HStack bg="bg" borderWidth="1px" gap="2" px="3" py="2" rounded="md" shadow="lg">
    <WidgetIcon icon={activeDrag.icon} boxSize="4" />
    <Text fontSize="md" fontWeight="700">
      {activeDrag.label}
    </Text>
  </HStack>
);
